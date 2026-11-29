"""The foreign class's donor law: the leave-one-out cohort label law (4.25 item 7 rev 3, section 2.4).

A foreign read is one read of another sequenced sample's homologue. Its donor label at a site is drawn from

    w_{-n}(k) = (sum_j z_j(k) - z_n(k)) / (N - 1),

z_j(k) sample j's mean homologue occupancy of label k (BACKGROUND included): the average of the two tracks' label
marginals of the painting chain's emission-label pair posterior, the same posterior the redraw law B is projected from
(genotype_laws.dosage_laws; shared.cohort.painting_leave_one_out). w is on the simplex by construction, excludes the
recipient exactly, and its allele marginal sum_k w_{-n}(k) A[t, k] is the leave-one-out cohort ALT frequency
(1 + q2 - q0) / 2 of the redraw law q_{-n} at every site: one law for the redraw and the foreign class.

w is constant on a segment: the run of sites whose genotype law comes from one posterior of one bin. In the
calibration's reference folds that is the part of a reference window one fold hides (each site's law is the fold's
prediction of its own hidden part, painting.calibration.hidden_part), so a reference window holds up to
``observation_fit_folds`` segments; in a painting it is the painting's decoding bin. A donor already present keeps
its label across a segment boundary; only new arrivals use the new segment's law (the consumers' kernels take the law
per site and keep the donor label in their state).

Label order. The occupancies are stored in a canonical label order: the assembly panel's trajectory classes for the
reference folds (each fold's label-continuity relabelling is undone per atomic span), the painting's own classes for a
painting. A consumer painting a relabelled or refitted panel binds its panel and its founder row maps relative to the
canonical panel (DonorLaw.bound): consumer founder k carries canonical founder maps[a, k] in atomic span a, and a
consumer class takes the occupancies of its founders' canonical classes, each canonical class split equally among its
member founders (exact when the class partitions agree, as label continuity requires).

Cost: the cohort sums are formed once per segment, O(N L) per segment; a consumer call gathers its rows' laws,
O(rows sites L). No fit and no rank condition.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ...core.errors import InvariantError

__all__ = ["DonorComponent", "DonorLaw", "label_occupancy", "fold_segments", "canonical_classes", "panel_structure",
           "reference_donor_law", "painting_donor_law"]


def label_occupancy(masses: np.ndarray, n_states: int) -> np.ndarray:
    """float64[N, B, S]: each sample's mean homologue occupancy of every label (BACKGROUND last) per bin, from the
    emission-label pair masses ``masses`` [N, S * S, B] (ordered pairs, first * S + second; error tracks emit as
    BACKGROUND), normalised by the pair total of the bin."""
    masses = np.asarray(masses, dtype=np.float64)
    samples, pairs, bins = masses.shape
    if pairs != n_states * n_states:
        raise InvariantError(f"label occupancy needs {n_states * n_states} ordered pairs, got {pairs}")
    grid = masses.reshape(samples, n_states, n_states, bins)
    first = grid.sum(axis=2)            # [N, S, B]: the first track's label marginal
    second = grid.sum(axis=1)           # [N, S, B]: the second track's
    total = first.sum(axis=1)           # [N, B]
    # A bin without mass (no reachable pair) keeps a uniform occupancy, a neutral donor law.
    occupancy = np.full((samples, n_states, bins), 1.0 / n_states)
    np.divide(0.5 * (first + second), total[:, None, :], out=occupancy, where=total[:, None, :] > 0.0)
    return np.ascontiguousarray(occupancy.transpose(0, 2, 1))


def panel_structure(panel):
    """(trajectory classes, selected contig columns int64[L], atomic span int64[L] of each selected site, founders,
    atomic span count) of a component panel: what a donor law needs to read the panel's labels. The span count is the
    panel's (its row maps have one row per atomic span), even when the last spans hold no selected site."""
    from .states import build_states

    states = build_states(panel.positions, panel.inference, panel.kept)
    columns = np.asarray(panel.site_indices(), dtype=np.int64)[states.site_indices]
    spans = np.searchsorted(np.asarray(panel.atomic_offsets, dtype=np.int64), states.site_indices, side="right") - 1
    return states.classes, columns, spans.astype(np.int64), int(panel.founders), len(panel.atomic_offsets)


def canonical_classes(classes, row_maps, spans):
    """int64[L, S - 1]: the canonical class of each class at each selected site, for a panel relabelled from the
    canonical one by ``row_maps`` (int[A, K]: new founder k carries old founder row_maps[a, k] in atomic span a; None:
    no relabelling) with the same trajectory classes ``classes`` (label continuity keeps them), ``spans`` int64[L] the
    atomic span of each selected site."""
    n_classes = len(classes)
    identity = np.broadcast_to(np.arange(n_classes, dtype=np.int64), (len(spans), n_classes))
    if row_maps is None:
        return np.ascontiguousarray(identity)
    founders = 1 + max(max(members) for members in classes)
    class_of = np.full(founders, -1, dtype=np.int64)
    for index, members in enumerate(classes):
        class_of[list(members)] = index
    representative = np.asarray([members[0] for members in classes], dtype=np.int64)
    row_maps = np.asarray(row_maps, dtype=np.int64)
    mapped = class_of[row_maps[:, representative]]          # [A, C]
    whole = all(np.all(class_of[row_maps[:, list(members)]] == mapped[:, [c]]) for c, members in enumerate(classes))
    if not whole or np.any(mapped < 0) or np.any(np.sort(mapped, axis=1) != np.arange(n_classes)):
        raise InvariantError("a relabelling of the painting panel changed its trajectory classes")
    return np.ascontiguousarray(mapped[np.asarray(spans, dtype=np.int64)])


def fold_segments(site_bin, labels):
    """Segments of the hidden sites of one fold: runs of consecutive hidden sites with one bin and one canonical
    label map. ``site_bin`` int64[H] the bin of each hidden site (each bin's hidden part is one contiguous run),
    ``labels`` int64[H, S - 1] the canonical class of each class at that site (canonical_classes). Returns (starts
    int64[G] positions into the hidden sites, bins int64[G])."""
    site_bin = np.asarray(site_bin, dtype=np.int64)
    if not len(site_bin):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    change = np.ones(len(site_bin), dtype=bool)
    change[1:] = (site_bin[1:] != site_bin[:-1]) | np.any(labels[1:] != labels[:-1], axis=1)
    starts = np.flatnonzero(change).astype(np.int64)
    return starts, site_bin[starts]


@dataclass(frozen=True)
class DonorComponent:
    """One component's canonical donor occupancies.

    columns: int64[L] contig columns of the component's selected sites (ascending); starts: int64[G] first selected
    site (index into columns) of each segment, starts[0] = 0; own: float64[N, G, S] each sample's mean homologue
    occupancy per segment (canonical labels, BACKGROUND last); sums: float64[G, S] its cohort sums; classes: the
    canonical trajectory classes (founder rows), spans: int64[L] the atomic span of each selected site, founders
    the panel's founder count and n_spans its atomic span count (None when the law cannot be bound to another panel:
    a painting's own law)."""

    columns: np.ndarray
    starts: np.ndarray
    own: np.ndarray
    sums: np.ndarray
    classes: tuple[tuple[int, ...], ...] | None = None
    spans: np.ndarray | None = None
    founders: int | None = None
    n_spans: int | None = None

    @classmethod
    def build(cls, columns, starts, own, **structure):
        own = np.ascontiguousarray(own, dtype=np.float64)
        starts = np.asarray(starts, dtype=np.int64)
        columns = np.asarray(columns, dtype=np.int64)
        if (own.ndim != 3 or own.shape[1] != len(starts) or not len(starts) or starts[0] != 0
                or np.any(np.diff(starts) <= 0) or starts[-1] >= len(columns)):
            raise InvariantError("donor occupancy segments do not tile the component's selected sites")
        return cls(columns, starts, own, own.sum(axis=0), **structure)


@dataclass(frozen=True)
class DonorLaw:
    """The leave-one-out donor law of one contig (module docstring): a provider (rows, contig columns, label ALT
    rows) -> float64[rows, sites, labels] for science.painting.read_inputs.ReadEmissionBuilder."""

    components: tuple[DonorComponent, ...]
    samples: int
    # component index -> (founder maps int[A, K], mixing [A, S', S], per-span class permutation int[S'] or None)
    bindings: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "_firsts", np.asarray([int(c.columns[0]) for c in self.components], dtype=np.int64))

    def _component(self, sites):
        index = int(np.searchsorted(self._firsts, int(sites[0]), side="right")) - 1
        if index < 0:
            raise InvariantError("donor law: a site precedes every component")
        component = self.components[index]
        position = np.searchsorted(component.columns, sites)
        if np.any(position >= len(component.columns)) or np.any(component.columns[np.minimum(
                position, len(component.columns) - 1)] != sites):
            raise InvariantError("donor law: the sites are not selected sites of one component")
        return index, component, position

    def canonical(self, rows, sites):
        """float64[rows, sites, S] the canonical law w_{-n} of the samples ``rows`` at contig columns ``sites``."""
        rows = np.asarray(rows, dtype=np.int64)
        sites = np.asarray(sites, dtype=np.int64)
        _, component, position = self._component(sites)
        n_states = component.own.shape[2]
        if self.samples < 2:
            return np.full((len(rows), len(sites), n_states), 1.0 / n_states)
        segment = np.searchsorted(component.starts, position, side="right") - 1
        own = component.own[rows[:, None], segment[None, :]]        # [R, T, S], gathered directly
        weights = (component.sums[segment][None] - own) / (self.samples - 1.0)
        # Rounding can leave -1e-17 where a label carries only the recipient's occupancy; the law is renormalised to
        # sum one exactly as the consumers require.
        np.maximum(weights, 0.0, out=weights)
        weights /= weights.sum(axis=2, keepdims=True)
        return weights

    def __call__(self, rows, sites, alt_rows):
        rows = np.asarray(rows, dtype=np.int64)
        sites = np.asarray(sites, dtype=np.int64)
        index, component, position = self._component(sites)
        weights = self.canonical(rows, sites)
        binding = self.bindings.get(index)
        if binding is not None:
            _, mixing, permutations = binding
            spans = component.spans[position]
            out = np.empty((len(rows), len(sites), mixing.shape[1]))
            order = np.argsort(spans, kind="stable")
            for use in np.split(order, np.flatnonzero(np.diff(spans[order])) + 1):
                span = int(spans[use[0]])
                if permutations[span] is not None:
                    out[:, use] = weights[:, use][:, :, permutations[span]]
                else:
                    out[:, use] = weights[:, use] @ mixing[span].T
            weights = out
        if weights.shape[2] != len(alt_rows):
            raise InvariantError(f"donor law has {weights.shape[2]} labels where the consumer has {len(alt_rows)}")
        return weights

    def label_classes(self, columns):
        """int64[A, K]: the canonical class whose occupancies founder row k of the panel at selected contig columns
        ``columns`` reads in atomic span a under the current binding (None for a painting's own law). Two rows with
        identical calls in a span still take different arrivals there unless they read the same canonical class."""
        columns = np.asarray(columns, dtype=np.int64)
        if not len(columns):
            return None
        index, component, _ = self._component(columns)
        if component.classes is None:
            return None
        class_of = np.full(component.founders, -1, dtype=np.int64)
        for c, members in enumerate(component.classes):
            class_of[list(members)] = c
        binding = self.bindings.get(index)
        maps = (np.broadcast_to(np.arange(component.founders, dtype=np.int64), (component.n_spans, component.founders))
                if binding is None else binding[0])
        return class_of[maps]

    def bound(self, classes, columns, row_maps=None, *, relative=False):
        """The law in the label order of a panel with trajectory classes ``classes`` at selected contig columns
        ``columns`` whose founder k carries founder ``row_maps[a, k]`` (int[A, K]; None: the same founders) of the
        canonical panel in atomic span a (``relative``: of the panel this law is currently bound to)."""
        columns = np.asarray(columns, dtype=np.int64)
        if not len(columns):
            return self
        index, component, _ = self._component(columns)
        if not np.array_equal(component.columns, columns):
            raise InvariantError("donor law: the bound panel's selected sites differ from the canonical panel's")
        if component.classes is None:
            raise InvariantError("donor law: a painting's own law is read in its own label order only")
        n_spans = component.n_spans
        founders = component.founders
        current = self.bindings.get(index)
        base = (np.broadcast_to(np.arange(founders, dtype=np.int64), (n_spans, founders))
                if current is None or not relative else current[0])
        if row_maps is None:
            maps = np.array(base, dtype=np.int64, copy=True)
        else:
            row_maps = np.asarray(row_maps, dtype=np.int64)
            if row_maps.shape != (n_spans, founders):
                raise InvariantError("donor law: row maps must be [atomic spans, founders]")
            maps = np.take_along_axis(base, row_maps, axis=1) if relative else row_maps.copy()
        canonical = component.classes
        if tuple(map(tuple, classes)) == tuple(canonical) and np.array_equal(
                maps, np.broadcast_to(np.arange(founders), maps.shape)):
            bindings = {k: v for k, v in self.bindings.items() if k != index}
            return replace(self, bindings=bindings)
        class_of = np.full(founders, -1, dtype=np.int64)
        for c, members in enumerate(canonical):
            class_of[list(members)] = c
        size = np.asarray([len(members) for members in canonical], dtype=np.float64)
        n_canonical, n_consumer = len(canonical) + 1, len(classes) + 1
        mixing = np.zeros((n_spans, n_consumer, n_canonical))
        for c, members in enumerate(classes):
            for founder in members:
                target = class_of[maps[:, founder]]
                np.add.at(mixing, (np.arange(n_spans), c, target), 1.0 / size[target])
        mixing[:, -1, -1] = 1.0
        if not np.allclose(mixing.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
            raise InvariantError("donor law: the bound panel's founders do not cover the canonical founders")
        # A span whose consumer classes each take exactly one canonical class (a whole-class relabelling) reads its
        # law by index: the same values as the product with its 0/1 mixing matrix.
        permutations = tuple(
            np.argmax(span_mix, axis=1) if np.all((span_mix == 0.0) | (span_mix == 1.0))
            and np.all((span_mix == 1.0).sum(axis=1) == 1) else None
            for span_mix in mixing
        )
        return replace(self, bindings={**self.bindings, index: (maps, mixing, permutations)})


def reference_donor_law(panels, columns, states, occupancy):
    """The calibration's donor law from the reference folds' segments (calibration.reference_fold): ``columns``
    int64[G] the contig column of each segment's first site, ``states`` int64[G] its component's label count,
    ``occupancy`` float64[N, G, S_max] the samples' canonical occupancies (zero beyond a component's labels), in the
    label order of the assembly ``panels`` (the canonical panels)."""
    columns = np.asarray(columns, dtype=np.int64)
    states = np.asarray(states, dtype=np.int64)
    occupancy = np.asarray(occupancy, dtype=np.float64)
    components = []
    for panel in panels:
        classes, selected, spans, founders, n_spans = panel_structure(panel)
        if not len(selected):
            continue
        use = (columns >= selected[0]) & (columns <= selected[-1])
        starts = np.searchsorted(selected, columns[use])
        n_states = len(classes) + 1
        if (np.any(starts >= len(selected)) or np.any(selected[np.minimum(starts, len(selected) - 1)] != columns[use])
                or np.any(states[use] != n_states)):
            raise InvariantError("reference donor occupancies disagree with the assembly panel")
        components.append(DonorComponent.build(selected, starts, occupancy[:, use, :n_states], classes=classes,
                                               spans=spans, founders=founders, n_spans=n_spans))
    return DonorLaw(tuple(components), occupancy.shape[0])


def painting_donor_law(painting, evidence_positions):
    """A finished painting's own donor law (its decoding bins, its own label order), the companion of
    shared.cohort.painting_cohort: None for a painting that carries no label occupancies."""
    components = []
    missing = 0
    for component in painting.components:
        if not len(component.states.positions):
            continue
        if component.label_occupancy is None:
            missing += 1
            continue
        columns = np.searchsorted(np.asarray(evidence_positions), component.states.positions)
        components.append(DonorComponent.build(columns, component.bins.starts, component.label_occupancy))
    if missing:
        if components:
            raise InvariantError("a painting carries label occupancies for some components only")
        return None
    return DonorLaw(tuple(components), len(painting.sample_ids))
