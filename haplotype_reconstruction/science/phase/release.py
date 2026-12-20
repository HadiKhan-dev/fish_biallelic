"""Release of one component: calls, phase, phase sets and their uncertainty from exact block posteriors.

For each sample, every other sample fixed at the converged MAP, the block's exact forward-backward
(kernels.forward_backward) gives posteriors of its ordered label pair per bin. The site model turns them into per-site
ordered allele posteriors (kernels.site_posteriors): given its label pair, each homologue carries its label's panel
allele except for a flip with that allele's conditional uncertainty (allele_evidence.py: the sample's direct
own-read term is removed with the fitted carriers, panel and empirical prior held fixed; indirect own-read
influence on those fitted quantities remains),
each homologue departs from its allele independently with probability 1 - sqrt(1 - eps), so that at least one of the
two departs with probability eps (the run's outlier rate, estimated at the painting calibration), a departing
homologue drawing its allele from the site's cohort ALT frequency q2 + q1 / 2 (release_kernels._flip_pair; not a
redraw of the whole genotype from the cohort genotype frequencies), and its own reads at the site weigh the
alternatives.

- Genotypes come from the unanchored posterior (the homologue-order gauge does not change unordered genotypes). A
  genotype is called where its posterior reaches ``genotype_posterior``; otherwise both alleles are unknown.
- Phase of a sample with a linked parent is anchored by parental origin (homologue k is the slot assigned to the
  slot-k parent: its copy where the chain's source is 0/1).
  A sample without a linked parent but with children is anchored by its children's chains: its homologue order is a
  convention that only they tie to its alleles, so the uncertainty of that order (with one child, the mirrored
  configuration costs only that child's tempered emissions) is no uncertainty about the phase of its sites relative to
  one another. In each interval between its forced breaks other than painting ties, its ordered posteriors are
  therefore those relative to its frame at the interval's strongest confidently heterozygous bin (P(heterozygous) >=
  ``phase_posterior``): P(M) post(. | M) + P(M') swap(post(. | M')), where M keeps each label pair's more probable
  orientation at that bin (``frame_mask``; an exact tie keeps the gauge's), M' holds the other orientations and swap
  exchanges the homologues. This is the exact posterior of the phase relative to the anchor: where the chain given M'
  mirrors the chain given M it equals the conditioned posterior, and where the children orient parts of the interval
  independently of the anchor (across a tie, or a label change on the homologue the sample's own transitions leave
  uncertain) those parts keep their uncertainty. An interval without such a bin keeps the unconditioned posterior.
  A sample with neither is a
  gauge sample: its chromosome is partitioned at hard cuts (forced breaks, below) and at every heterozygous bin where,
  given the current partition's anchor, the orientation of its alleles is uncertain: the median over the bin's
  witness sites of max(P01, P10) / (P01 + P10) falls below ``set_posterior`` (a wrong continuation misphases the rest
  of the set). The set statistic reads the release's site model with no departure: the label pair, its panel-allele
  flips and the run's misread channel (``_piece_orientation``). A departure moves one homologue off its label at one
  site; it says nothing about which homologue carries which label, the frame a set continues, and an isolated one
  is absorbed by the median over the bin's witness sites (the sites confidently heterozygous, P(heterozygous) >=
  ``genotype_posterior``, under that model). The per-site phase calls keep the departure (below).
  Uncertainty about which labels a sample carries does not break its phase where the
  candidate labels carry the same alleles at its sites (the orientation is then still determined). Each partition is
  anchored at its strongest confidently heterozygous bin (P(heterozygous) >= ``phase_posterior``) by the gauge "homologue
  0 carries the label ranked first", labels ranked by how closely their panel alleles at the bin match homologue 0 of
  the bin's most probable pair (``anchor_mask``; no decoded label is assumed; where that pair's alleles never differ
  in the bin, by label index); a partition without such a bin releases no phase.
- Forced breaks (``break_bins``, chosen by the stage): a sample without a linked parent breaks its phase sets at its
  painting tie boundaries (the painting's track order there is a convention), and every sample breaks at the junction
  candidates where it carries both junction labels, unless the parental homologue it copies there is pinned by the
  parent's own reads (junctions.withheld_joins). A break is recorded at its own bin, never moved to the next anchor,
  and no phase is released across it. A sample anchored by its children takes its orientation from their chains on
  both sides of a painting tie, so it keeps a tie break (one that is not also a withheld join) only where that
  orientation is uncertain beside it: where the orientation certainty above, under its children-anchored posterior,
  is below ``set_posterior`` at the nearest bin with a witness site on either side (``_bridged_ties``). Each solve
  decides for itself, and the agreement keeps a break that either solve keeps.
- A child with two fitted incoming parents breaks symmetrically at `(left + 1, right)` of a tied transmission passage
  when the relative-order odds fall below the usual set-continuation odds (FP20). The test only adds break bins.
- A heterozygous call is released phased where its ordered posterior reaches ``phase_posterior``; otherwise it is
  released unphased (frame_undetermined bits 0 and 1).
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np

from ...contracts.phase import ReleaseTables, SampleRelease
from ...contracts.roles import record_field
from ...core.positions import insertion_indices
from ..shared.cohort import dosage_window
from ..shared.yield_loss import PhaseYieldContext, patch_site_posteriors_yield
from . import release_kernels as kernels
from .allele_evidence import own_terms
from .model import LabelModel
from .parameters import RELEASE_ADVANCE_TERMS, RELEASE_WINDOW, PhaseParameters
from .switch_refine import (
    ParentHomologues,
    SwitchRefineContext,
    build_zone_orient_cache,
    orient_zone_slice_from_posts,
    refine_sample_posteriors,
)
from .transmission_passages import _contiguous_slice, transmission_breaks
from .window import site_windows

# Checkpoint alpha/beta and stream block emissions when B exceeds this threshold in unrefined release.
_CHAIN_CHECKPOINT_MIN_B = 64
_PAIR_DOM_CHUNK = 256


class _DenseChainCursor:
    """Zero-copy cursor over materialized ``(alpha, beta)`` arrays."""

    __slots__ = ("_alpha", "_beta")

    def __init__(self, alpha: np.ndarray, beta: np.ndarray):
        self._alpha = alpha
        self._beta = beta

    def alpha_at(self, b: int) -> np.ndarray:
        return self._alpha[b]

    def beta_at(self, b: int) -> np.ndarray:
        return self._beta[b]

    def alpha_slice(self, lo: int, hi: int) -> np.ndarray:
        return self._alpha[lo:hi]

    def beta_slice(self, lo: int, hi: int) -> np.ndarray:
        return self._beta[lo:hi]


class _DenseChain:
    __slots__ = ("_cursor",)

    def __init__(self, alpha: np.ndarray, beta: np.ndarray):
        self._cursor = _DenseChainCursor(alpha, beta)

    def cursor(self) -> _DenseChainCursor:
        return self._cursor


class _CheckpointedChainCursor:
    """Per-worker cached slice reader reconstructing ``alpha`` / ``beta`` from ``O(sqrt(B))`` checkpoints."""

    __slots__ = ("_chain", "_fci", "_fseg", "_bci", "_bseg")

    def __init__(self, chain: _CheckpointedChain):
        self._chain = chain
        self._fci = -1
        self._fseg: np.ndarray | None = None
        self._bci = -1
        self._bseg: np.ndarray | None = None

    def _fwd_seg(self, ci: int) -> np.ndarray:
        if self._fci == ci and self._fseg is not None:
            return self._fseg
        ch = self._chain
        seg_lo = ci * ch.stride
        seg_hi = min(ch.B, seg_lo + ch.stride)
        seg = np.empty((seg_hi - seg_lo, ch.n0, ch.n1, ch.G), dtype=np.float64)
        seg[0] = ch.chk_alpha[ci]
        if seg_hi - seg_lo > 1:
            seg[1:] = kernels.forward_from(seg[0], ch.em, ch.T0, ch.T1, ch.TG, seg_lo + 1, seg_hi)
        self._fci = ci
        self._fseg = seg
        return seg

    def _bwd_seg(self, ci: int) -> np.ndarray:
        if self._bci == ci and self._bseg is not None:
            return self._bseg
        ch = self._chain
        seg_lo = ci * ch.stride
        seg_hi = min(ch.B, seg_lo + ch.stride)
        seg = np.empty((seg_hi - seg_lo, ch.n0, ch.n1, ch.G), dtype=np.float64)
        seg[-1] = ch.chk_beta[ci]
        if seg_hi - seg_lo > 1:
            seg[:-1] = kernels.backward_to(seg[-1], ch.em, ch.T0, ch.T1, ch.TG, seg_lo, seg_hi - 1, ch.all_true)
        self._bci = ci
        self._bseg = seg
        return seg

    def alpha_at(self, b: int) -> np.ndarray:
        st = self._chain.stride
        return self._fwd_seg(b // st)[b % st]

    def beta_at(self, b: int) -> np.ndarray:
        st = self._chain.stride
        return self._bwd_seg(b // st)[b % st]

    def alpha_slice(self, lo: int, hi: int) -> np.ndarray:
        ch = self._chain
        if lo >= hi:
            return np.empty((0, ch.n0, ch.n1, ch.G), dtype=np.float64)
        st = ch.stride
        ci0, ci1 = lo // st, (hi - 1) // st
        if ci0 == ci1:
            base = ci0 * st
            return self._fwd_seg(ci0)[lo - base : hi - base]
        out = np.empty((hi - lo, ch.n0, ch.n1, ch.G), dtype=np.float64)
        pos = 0
        for ci in range(ci0, ci1 + 1):
            base = ci * st
            s_lo, s_hi = max(lo, base) - base, min(hi, base + st) - base
            w = s_hi - s_lo
            out[pos : pos + w] = self._fwd_seg(ci)[s_lo:s_hi]
            pos += w
        return out

    def beta_slice(self, lo: int, hi: int) -> np.ndarray:
        ch = self._chain
        if lo >= hi:
            return np.empty((0, ch.n0, ch.n1, ch.G), dtype=np.float64)
        st = ch.stride
        ci0, ci1 = lo // st, (hi - 1) // st
        if ci0 == ci1:
            base = ci0 * st
            return self._bwd_seg(ci0)[lo - base : hi - base]
        out = np.empty((hi - lo, ch.n0, ch.n1, ch.G), dtype=np.float64)
        for ci in range(ci1, ci0 - 1, -1):
            base = ci * st
            s_lo, s_hi = max(lo, base) - base, min(hi, base + st) - base
            dst_lo = base + s_lo - lo
            out[dst_lo : dst_lo + (s_hi - s_lo)] = self._bwd_seg(ci)[s_lo:s_hi]
        return out


class _CheckpointedChain:
    __slots__ = ("chk_alpha", "chk_beta", "stride", "em", "T0", "T1", "TG", "B", "n0", "n1", "G", "all_true")

    def __init__(self, chk_alpha, chk_beta, stride: int, em, T0, T1, TG):
        self.chk_alpha = chk_alpha
        self.chk_beta = chk_beta
        self.stride = int(stride)
        self.em = em
        self.T0 = T0
        self.T1 = T1
        self.TG = TG
        self.B, self.n0, self.n1, self.G = (int(d) for d in em.shape)
        self.all_true = np.ones((self.n0, self.n1), dtype=np.bool_)

    def cursor(self) -> _CheckpointedChainCursor:
        return _CheckpointedChainCursor(self)


@dataclass(frozen=True)
class ReleaseInputs:
    """One sample's site release inputs (FP14-FP19), borrowed without mutation.

    Site axes contain only released component sites. GLs are float32[L,3] to match the evidence input precision;
    all uncertainty and decision arithmetic is float64.
    """

    config: PhaseParameters = record_field("state", units="1", dtype="PhaseParameters", stored=False)
    site_bin: np.ndarray = record_field("state", units="1", dtype="int64", stored=False)
    site_alleles: np.ndarray = record_field("state", units="1", dtype="int8", stored=False)
    site_gl: np.ndarray = record_field("evidence", units="1", dtype="float32", stored=False)
    site_cohort: np.ndarray | Callable[[int, int], np.ndarray] = record_field("state", units="probability", dtype="float64", stored=False)
    break_bins: tuple[int, ...] = record_field("call", units="1", dtype="bin_indices", stored=False)
    tie_bins: tuple[int, ...] = record_field("call", units="1", dtype="bin_indices", stored=False)
    allele_evidence: np.ndarray = record_field("state", units="nats", dtype="float64", stored=False)
    flips: np.ndarray = record_field("state", units="probability", dtype="float64", stored=False)
    logit_prior: float = record_field("state", units="nats", dtype="float64", stored=False)
    robust_epsilon: float = record_field("state", units="probability", dtype="float64", stored=False)
    excluded: bool = record_field("call", units="1", dtype="bool", stored=False)
    windowed: bool = record_field("diagnostic", units="1", dtype="bool", stored=False, default=True)
    scores: bool = record_field("diagnostic", units="1", dtype="bool", stored=False, default=False)
    chain: bool = record_field("diagnostic", units="1", dtype="bool", stored=False, default=True)
    allele_misread: float = record_field("state", units="probability", dtype="float64", stored=False, default=0.0)
    # The solve's per-window contiguous copies of site_alleles and flips (shared_windows), shared by all samples.
    shared_windows: dict | None = record_field("diagnostic", units="1", dtype="dict | None", stored=False, default=None)
    # Optional calibrated interior departure rate for site release and switch-zone emissions (None: robust_epsilon).
    release_epsilon: float | None = record_field("state", units="probability", dtype="float64 | None", stored=False, default=None)
    # Optional sparse per-component read-yield context (FR10; None: standard unordered observation law everywhere).
    yield_ctx: PhaseYieldContext | None = record_field("state", units="1", dtype="PhaseYieldContext | None", stored=False, default=None)
    # Optional per-state pooled-class row-mixture flip floor float64[S, m] (D10-06; None when all classes unanimous).
    mix_flips: np.ndarray | None = record_field("state", units="probability", dtype="float64 | None", stored=False, default=None)
    founder_weight: float = record_field("state", units="probability", dtype="float64", stored=False, default=1.0)


def shared_windows(site_bin: np.ndarray, alleles: np.ndarray, flips: np.ndarray) -> dict:
    """{(lo, hi): (alleles [S, w], flips [S, w])} contiguous, for the release's site windows (RELEASE_WINDOW)."""
    return {
        (lo, hi): (np.ascontiguousarray(alleles[:, lo:hi]), np.ascontiguousarray(flips[:, lo:hi]))
        for lo, hi in site_windows(site_bin, window=RELEASE_WINDOW)
    }


def release_tables(model: LabelModel, n: int) -> ReleaseTables:
    """Build owned exact-posterior factors with private descendant scratch per sample."""
    kinds = model.kinds(n)
    values = kernels.block_tables(
        n,
        kinds,
        model.parents(n),
        model.E,
        model.X,
        model.V,
        model.par,
        model.release_desc[n],
        model.child_tracks[n],
        np.full_like(model.mark, -1),
        model.S,
        model.lstay,
        model.lmove,
        model.mstay,
        model.mmove,
        model.ain,
        model.astay,
        model.bout,
        model.init_copy,
        model.init_bottom,
        model.ldest,
        model.bstay,
    )
    emissions, transition0, transition1, gauge_transition, labels0, labels1 = values
    return ReleaseTables(emissions, transition0, transition1, gauge_transition, labels0, labels1, kinds)


def label_pair_posterior(post, labs0, labs1, S):
    """float64 [B, S, S] ordered label-pair posteriors from block-state posteriors post [B, n0, n1]."""
    return kernels.label_pairs(post, labs0, labs1, int(S))


def bin_orientation(ordered, site_bin, tau_g, B):
    """Per-bin median orientation certainty over confidently heterozygous sites; NaN without such a site.

    With ``ordered`` the release's site posteriors at no departure (epsilon 0) this is the set statistic: a site is
    then heterozygous only where a candidate label pair, or a flip of a panel allele, makes it so, so every confident
    site is a witness about the frame."""
    return kernels.orientation(ordered, site_bin, float(tau_g), int(B))


def _allele_rank_mask(x, y, S, labels0, labels1, alleles):
    """Strict total-order mask putting label ``x`` first (homologue 0) and ``y`` last (homologue 1) by allele
    resemblance over informative sites where ``alleles[x] != alleles[y]``, falling back to label index."""
    first, second = alleles[x], alleles[y]
    informative = (first >= 0) & (second >= 0) & (first != second)
    if not informative.any():
        return labels0[:, None] < labels1[None, :]
    panel = alleles[:, informative]
    resemblance = (panel == first[informative]).sum(axis=1) - (panel == second[informative]).sum(axis=1)
    tie = np.arange(S)
    tie[x], tie[y] = -1, S  # x scores the most and y the least possible: first and last within their scores
    rank = np.empty(S, dtype=np.int64)
    rank[np.lexsort((tie, -resemblance))] = np.arange(S)
    return rank[labels0][:, None] < rank[labels1][None, :]


def anchor_mask(pair_posterior, labels0, labels1, alleles):
    """The anchor mask bool [n0, n1] of a gauge partition: homologue 0 carries the label ranked first.

    pair_posterior float64 [S, S]: the anchor bin's unanchored ordered label-pair posterior; labels0 [n0], labels1
    [n1]: the block states' labels there; alleles int8 [S, k]: the panel alleles at the bin's k sites (-1 unknown).
    Labels are ranked by how closely their alleles match homologue 0 of the bin's most probable unordered pair {x, y}
    taken in label order (x < y): over the bin's sites where a_x and a_y are known and differ, the number of sites at
    which a label carries a_x minus the number at which it carries a_y (an unknown allele counts for neither). Equal
    scores keep x first among the labels that score as x and y last among those that score as y (a label carrying a_x
    at every such site is not put before x, which would split x across homologues), otherwise label index. The ranking
    is a strict total order, so the mask keeps one ordering of every unordered pair of distinct labels. Together
    with half weight on homozygotes in _gauge_messages, this preserves the unordered posterior. Ranking by the panel
    alleles fixes the allele frame where the bin's posterior splits between pairs that share a label in swapped
    sorted positions, which label order would put on opposite homologues. Where a_x and a_y never differ in the bin
    the alleles give no frame and the mask is label order, "homologue 0 carries the smaller label"; where no
    posterior mass sits on pairs that the ranking orders against label order, it selects the same mass as that mask.
    """
    S = pair_posterior.shape[0]
    if S < 2:
        return labels0[:, None] < labels1[None, :]
    sym = pair_posterior + pair_posterior.T
    x, y = divmod(int(np.argmax(np.triu(sym, 1))), S)
    if x == y:
        return labels0[:, None] < labels1[None, :]
    return _allele_rank_mask(x, y, S, labels0, labels1, alleles)


def _gauge_messages(alpha, beta, order, labels0, labels1):
    """Anchor factors for a free childless sample with an exchangeable pair of slots.

    Half the mass of each unordered pair survives. For a homozygote both orders are the same state,
    so halve its weight explicitly. The anchor itself uses weighted alpha and the original beta.
    The backward extension starts from weighted beta instead, applying the factor exactly once.
    """
    same = labels0[:, None] == labels1[None, :]
    allowed = order | same
    forward = kernels.restricted(alpha, allowed)
    backward = beta.copy()
    forward[same] -= np.log(2.0)
    backward[same] -= np.log(2.0)
    return forward, backward, allowed


def _smoothstep_scalar(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def frame_weights(pair_posterior, labels0, labels1, alleles, *, margin: float = 0.05):
    """Continuous float64 [n0, n1] orientation weights in [0, 1] for a children-framed sample (D10-20).

    Satisfies exact complementarity ``w(x, y) + w(y, x) == 1.0`` for distinct labels and ``w(x, x) == 1.0`` on
    homozygotes. The dominant unordered pair fixes the piece's allele frame ``g`` (``_allele_rank_mask``) with
    crisp ``1.0 / 0.0`` weight so the majority/minority gauge decomposition stays unmixed even when child linkage
    is weak (e.g. across a protected interval). Every secondary pair ``(x, y)`` blends C^1-smoothly between its
    child orientation ``c = (P(x, y) > P(y, x))`` and the allele frame ``g`` via ``a = smoothstep(|rel| / margin)``,
    eliminating discrete flips across ``P(x, y) == P(y, x)`` while matching ``frame_mask`` identically whenever
    ``|rel| == 0`` or ``|rel| >= margin``.
    """
    S = pair_posterior.shape[0]
    forward = pair_posterior[labels0[:, None], labels1[None, :]]
    backward = pair_posterior[labels1[None, :], labels0[:, None]]
    homozygous = labels0[:, None] == labels1[None, :]
    if S < 2:
        gauge = labels0[:, None] < labels1[None, :]
        return np.where(gauge | homozygous, 1.0, 0.0)
    sym = pair_posterior + pair_posterior.T
    x_dom, y_dom = divmod(int(np.argmax(np.triu(sym, 1))), S)
    dom_sum = float(pair_posterior[x_dom, y_dom] + pair_posterior[y_dom, x_dom]) if x_dom != y_dom else 0.0
    dom_asym = (
        abs(float(pair_posterior[x_dom, y_dom] - pair_posterior[y_dom, x_dom])) / dom_sum if dom_sum > 0.0 else 0.0
    )
    if x_dom != y_dom and dom_asym > 0.0:
        if pair_posterior[x_dom, y_dom] >= pair_posterior[y_dom, x_dom]:
            gauge = _allele_rank_mask(x_dom, y_dom, S, labels0, labels1, alleles)
        else:
            gauge = _allele_rank_mask(y_dom, x_dom, S, labels0, labels1, alleles)
    else:
        gauge = anchor_mask(pair_posterior, labels0, labels1, alleles)
    w_gauge = np.where(gauge, 1.0, 0.0)
    m_val = max(float(margin), 1e-12)
    g_dom = _smoothstep_scalar(dom_asym / (0.05 * m_val))
    denom = forward + backward
    abs_rel = np.divide(np.abs(forward - backward), denom, out=np.zeros_like(denom), where=denom > 0.0)
    u = np.clip(abs_rel / m_val, 0.0, 1.0)
    a_pair = g_dom * (u * u * (3.0 - 2.0 * u))
    c_child = np.where(forward > backward, 1.0, 0.0)
    w_pair = a_pair * c_child + (1.0 - a_pair) * w_gauge
    return np.where(homozygous, 1.0, w_pair)


def frame_mask(pair_posterior, labels0, labels1, alleles):
    """The frame mask bool [n0, n1] of a sample anchored by its children, at its anchor bin.

    pair_posterior float64 [S, S]: the bin's unconditioned ordered label-pair posterior, which its children's chains
    orient; labels0 [n0], labels1 [n1]: the block states' labels there; alleles int8 [S, k]: the panel alleles at the
    bin's k sites. Each pair of distinct labels keeps its more probable orientation, P(x, y) > P(y, x); a pair whose
    two orientations are exactly equally probable (its children give it no frame) is aligned with the dominant
    oriented pair's allele frame (or ``anchor_mask`` when the dominant pair itself is symmetric). Homozygous pairs are
    always allowed. One ordering of every unordered pair is kept; the complement holds the other orderings, the other
    frame M' of the release's mixture."""
    S = pair_posterior.shape[0]
    forward = pair_posterior[labels0[:, None], labels1[None, :]]
    backward = pair_posterior[labels1[None, :], labels0[:, None]]
    if S < 2:
        gauge = labels0[:, None] < labels1[None, :]
    else:
        off = pair_posterior.copy()
        np.fill_diagonal(off, -1.0)
        x_dom, y_dom = divmod(int(np.argmax(off)), S)
        if x_dom != y_dom and pair_posterior[x_dom, y_dom] > pair_posterior[y_dom, x_dom]:
            gauge = _allele_rank_mask(x_dom, y_dom, S, labels0, labels1, alleles)
        else:
            gauge = anchor_mask(pair_posterior, labels0, labels1, alleles)
    homozygous = labels0[:, None] == labels1[None, :]
    return (forward > backward) | ((forward == backward) & (gauge | homozygous))


def _site_posteriors(post, site_bin, alleles, gl, cohort, epsilon, flips, lo=0, hi=None, shared=None, allele_misread=0.0):
    """kernels.site_posteriors over the sites [lo, hi) with the sample's flip arrays ``flips`` (flips [S, m],
    own_state [2, m], own_flip [2, m]); ``shared``: the solve's window copies of alleles and flips[0]."""
    hi = len(site_bin) if hi is None else hi
    if lo == 0 and hi == len(site_bin):
        return kernels.site_posteriors(post, site_bin, alleles, gl, cohort, epsilon, *flips, allele_misread)
    window = None if shared is None else shared.get((lo, hi))
    if window is None:
        window = (_contiguous_slice(alleles, lo, hi, allow_f=True), _contiguous_slice(flips[0], lo, hi))
    return kernels.site_posteriors(
        post,
        site_bin[lo:hi],
        window[0],
        gl[lo:hi],
        cohort,
        epsilon,
        window[1],
        *(_contiguous_slice(a, lo, hi) for a in flips[1:]),
        allele_misread,
    )


def sample_flips(model, n, ctx):
    """(flips [S, m], own_state [2, m], own_flip [2, m]) of sample n (kernels.site_posteriors): the solve's flip
    probabilities, with the labels of n's own MAP pair recomputed without n's reads (allele_evidence.own_terms)."""
    site_bin, alleles = ctx.site_bin, ctx.site_alleles
    state = np.empty((2, len(site_bin)), dtype=np.int64)
    flip = np.empty((2, len(site_bin)), dtype=np.float64)
    yctx = ctx.yield_ctx
    slot_all = None if yctx is None else yctx.table.site_slot
    windows = site_windows(site_bin, window=RELEASE_WINDOW) if ctx.windowed else ((0, len(site_bin)),)
    for left, right in windows:
        labels = np.ascontiguousarray(model.X[n][:, site_bin[left:right]])
        state[:, left:right], flip[:, left:right] = own_terms(
            labels, alleles[:, left:right], ctx.site_gl[left:right], ctx.robust_epsilon,
            bool(ctx.excluded), ctx.allele_evidence[:, left:right], ctx.logit_prior,
            dosage_window(ctx.site_cohort, left, right), ctx.allele_misread,
            yield_ctx=yctx, sample=n, site_slot=None if slot_all is None else slot_all[left:right],
            founder_weight=ctx.founder_weight,
        )
    if ctx.mix_flips is not None and len(site_bin) > 0:
        cols = np.arange(len(site_bin), dtype=np.int64)
        for t in (0, 1):
            valid = state[t] >= 0
            if np.any(valid):
                flip[t, valid] = np.maximum(flip[t, valid], ctx.mix_flips[state[t, valid], cols[valid]])
    return ctx.flips, state, flip


def _piece_orientation(
    lp,
    site_bin,
    alleles,
    gl,
    flips,
    tau_g,
    lo_bin,
    hi_bin,
    windowed=True,
    allele_misread=0.0,
    *,
    yield_ctx: PhaseYieldContext | None = None,
    sample: int = 0,
    site_offsets=None,
    witness_mass=None,
):
    """The set statistic of the bins [lo_bin, hi_bin), float64 [hi_bin - lo_bin], under their label-pair posteriors
    ``lp`` [hi_bin - lo_bin, S, S]: bin_orientation of the release's site posteriors at no departure (epsilon 0, so
    no genotype law enters), using whole-bin site windows as the workspace bound."""
    bins = hi_bin - lo_bin
    if site_offsets is None:
        lo, hi = np.searchsorted(site_bin, (lo_bin, hi_bin))
    else:
        lo, hi = int(site_offsets[lo_bin]), int(site_offsets[hi_bin])
    orientation = np.full(bins, np.nan)
    if hi <= lo:
        return orientation
    y_active = yield_ctx is not None and yield_ctx.corrected[sample] < 1.0
    if y_active:
        y_slot = yield_ctx.table.site_slot
        y_rho = yield_ctx.table.state_rho
        y_counts = yield_ctx.counts_active[sample]
        y_err = float(yield_ctx.error[sample])
        y_het = float(yield_ctx.het[sample])
        y_inv = yield_ctx.inverse
    win_size = max(1, int(RELEASE_WINDOW))
    windows = site_windows(site_bin, lo, hi, window=win_size) if (windowed or (hi - lo) > win_size) else ((lo, hi),)
    for left, right in windows:
        local = site_bin[left:right] - lo_bin
        al_view = alleles if (left == 0 and right == alleles.shape[1]) else alleles[:, left:right]
        span_contig = (al_view.flags.c_contiguous or al_view.flags.f_contiguous) and all(
            (a if (left == 0 and right == a.shape[1]) else a[:, left:right]).flags.c_contiguous for a in flips
        )
        if (right - left) <= win_size or (span_contig and not windowed):
            window_alleles = _contiguous_slice(alleles, left, right, allow_f=True)
            window_flips = tuple(_contiguous_slice(a, left, right) for a in flips)
            window_gl = gl[left:right]
            law = dosage_window(None, left, right)
            label_only = kernels.site_posteriors(
                lp, local, window_alleles, window_gl, law, 0.0, *window_flips, allele_misread
            )
            if y_active and bool(np.any(y_slot[left:right] >= 0)):
                patch_site_posteriors_yield(
                    label_only, lp, local, window_alleles, window_gl, law, 0.0, window_flips, allele_misread,
                    y_slot[left:right], y_rho, y_counts, y_err, y_het, y_inv,
                    corrected=float(yield_ctx.corrected[sample]),
                )
        else:
            # Sub-chunk oversized single bins when contiguous copies are required so per-worker scratch stays bounded.
            label_only = np.empty((4, right - left), dtype=np.float64)
            for s_lo in range(left, right, win_size):
                s_hi = min(right, s_lo + win_size)
                loc_s = local[s_lo - left : s_hi - left]
                w_al = _contiguous_slice(alleles, s_lo, s_hi, allow_f=True)
                w_fl = tuple(_contiguous_slice(a, s_lo, s_hi) for a in flips)
                w_gl = gl[s_lo:s_hi]
                law_s = dosage_window(None, s_lo, s_hi)
                out_s = kernels.site_posteriors(lp, loc_s, w_al, w_gl, law_s, 0.0, *w_fl, allele_misread)
                if y_active and bool(np.any(y_slot[s_lo:s_hi] >= 0)):
                    patch_site_posteriors_yield(
                        out_s, lp, loc_s, w_al, w_gl, law_s, 0.0, w_fl, allele_misread,
                        y_slot[s_lo:s_hi], y_rho, y_counts, y_err, y_het, y_inv,
                        corrected=float(yield_ctx.corrected[sample]),
                    )
                label_only[:, s_lo - left : s_hi - left] = out_s
        first_l, last_l = int(local[0]), int(local[-1]) + 1
        bins_local = local - first_l
        orientation[first_l:last_l] = bin_orientation(label_only, bins_local, tau_g, last_l - first_l)
        if witness_mass is not None:
            # Keep the support separate from the neutral continuation value.
            witness_mass[lo_bin + first_l : lo_bin + last_l] = _orientation_support(
                label_only, bins_local, tau_g, last_l - first_l
            )
    return orientation


def _anchor_score(het_conf: float, n_het_sites: float, pair_dom: float) -> float:
    """Continuous float64 composite anchor score replacing 6-decimal rounding cliffs (D10-18).

    Weights preserve the primary/secondary/tertiary ordering (het_conf > n_het_sites > pair_dom) while
    remaining smooth everywhere: saturated het_conf differences (< 1e-6) yield continuously to site count
    and pair dominance without discrete ``round(..., 6)`` jumps.
    """
    return float(het_conf) + 1e-5 * math.log1p(max(0.0, float(n_het_sites))) + 1e-8 * float(pair_dom)


class _AnchorIndex:
    """Linear-size range maxima, preserving the midpoint and solve-direction tie rules.

    Within a log-sized block, a word holds the decreasing stack at each end position.
    The surviving bit nearest the left bound is the maximum. Across whole blocks,
    use a sparse table of maxima, O((B / log B) log B) entries. Save the first and
    last maximum to locate midpoint ties without a search across the whole contig.
    """

    def __init__(self, candidates: np.ndarray, het_conf: np.ndarray, n_het_sites: np.ndarray, pair_dom: np.ndarray):
        bins = candidates.tolist()
        self._prefix = np.zeros(len(het_conf) + 1, dtype=np.int64)
        self._prefix[candidates + 1] = 1
        np.cumsum(self._prefix, out=self._prefix)
        self._width = max(1, len(bins).bit_length())
        self._keys = []
        self._occurrences = []
        self._masks = []
        by_key = {}
        first = last = 0
        blocks = []
        # Each mask depends on the previous one. Each position enters and leaves each stack once.
        for i, b in enumerate(bins):
            key = _anchor_score(float(het_conf[b]), float(n_het_sites[b]), float(pair_dom[b]))
            self._keys.append(key)
            bucket = by_key.setdefault(key, [])
            self._occurrences.append((bucket, len(bucket)))
            bucket.append(b)
            offset = i % self._width
            base = i - offset
            if offset == 0:
                first = last = 0
            while first and self._keys[base + first.bit_length() - 1] < key:
                first ^= 1 << (first.bit_length() - 1)
            while last and self._keys[base + last.bit_length() - 1] <= key:
                last ^= 1 << (last.bit_length() - 1)
            first |= 1 << offset
            last |= 1 << offset
            self._masks.append((first, last))
            if offset + 1 == self._width or i + 1 == len(bins):
                blocks.append(self._within(base, i))
        self._levels = [blocks]
        step = 1
        while len(blocks) > step:
            blocks = [self._combine(x, y) for x, y in zip(blocks, blocks[step:], strict=False)]
            self._levels.append(blocks)
            step *= 2

    def _combine(self, left, right):
        a, b = self._keys[left[0]], self._keys[right[0]]
        return left if a > b else right if b > a else (left[0], right[1])

    def _within(self, left, right):
        offset = left % self._width
        a, b = self._masks[right]
        a >>= offset
        b >>= offset
        return left + (a & -a).bit_length() - 1, left + (b & -b).bit_length() - 1

    def best(self, lo: int, hi: int, rev: bool) -> int:
        left, right = int(self._prefix[lo]), int(self._prefix[hi]) - 1
        if left > right:
            return -1
        width = self._width
        low, high = left // width, right // width
        if low == high:
            a, b = self._within(left, right)
        else:
            best = self._within(left, (low + 1) * width - 1)
            length = high - low - 1
            if length:
                level = length.bit_length() - 1
                table = self._levels[level]
                best = self._combine(best, self._combine(table[low + 1], table[high - (1 << level)]))
            a, b = self._combine(best, self._within(high * width, right))
        bucket, start = self._occurrences[a]
        end = self._occurrences[b][1]
        mid = lo + hi - 1
        target = (mid + 1) // 2
        if bucket[start] >= target:
            return bucket[start]
        if bucket[end] < target:
            return bucket[end]
        # Gallop from both ends. Cost O(1 + log(1 + smaller side)) sums to O(B)
        # across the recursive partition because each anchor separates two disjoint subranges.
        step = 1
        while start + step < end - step and bucket[start + step] < target <= bucket[end - step]:
            step *= 2
        if start + step <= end and bucket[start + step] >= target:
            pos = bisect_left(bucket, target, start, start + step + 1)
        else:
            pos = bisect_left(bucket, target, max(start, end - step), end + 1)
        before, after = bucket[pos - 1], bucket[pos]
        return after if before + after < mid or (before + after == mid and rev) else before


_TIE_FLANK_WITNESSES = 4


def _orientation_support(ordered, site_bin, tau_g, bins):
    """Effective witness mass per bin, capped at one as in the orientation quantile."""
    lo = max(0.5, 1.0 - 10.0 * (1.0 - tau_g))
    het = ordered[1] + ordered[2]
    u = np.clip((het - lo) / max(tau_g - lo, 1e-12), 0.0, 1.0)
    return np.minimum(1.0, np.bincount(site_bin, weights=u * u * (3.0 - 2.0 * u), minlength=bins))


def _bridged_ties(ties, orientation, tau_s, witness_mass=None):
    """The painting-tie cuts (bins) that a sample anchored by its children bridges (D10-21).

    Integrates orientation certainty across a symmetric distance-decayed flank window (up to
    ``_TIE_FLANK_WITNESSES`` nearest witness bins per side within the inter-tie segment, decaying by ``0.5 ** dist``
    from the tie cut, falling back to the single nearest witness beyond an empty inter-tie segment). Bridges cut
    ``c`` iff the smaller of the left and right flank weighted means reaches ``tau_s``. Strictly mirror-symmetric.
    """
    n_bins = len(orientation)
    witnesses = ~np.isnan(orientation)
    if witness_mass is not None:
        witnesses &= witness_mass > 0.0
    informative = np.flatnonzero(witnesses)
    if len(informative) == 0:
        return set()
    prefix = np.r_[0, np.cumsum(witnesses)]
    sorted_ties = sorted({int(c) for c in ties if 0 <= int(c) <= n_bins})
    out = set()
    for ti, c in enumerate(sorted_ties):
        k = int(prefix[c])
        if not (0 < k < len(informative)):
            continue
        prev_tie = sorted_ties[ti - 1] if ti > 0 else 0
        next_tie = sorted_ties[ti + 1] if ti + 1 < len(sorted_ties) else n_bins
        # Left flank: up to _TIE_FLANK_WITNESSES closest witness bins < c (preferring [prev_tie, c))
        l_num = l_den = l_mass = 0.0
        l_used = 0
        idx_l = k - 1
        d0_l = c - 1 - int(informative[idx_l])
        while idx_l >= 0 and l_used < _TIE_FLANK_WITNESSES:
            b = int(informative[idx_l])
            if b < prev_tie and l_used > 0:
                break
            w = 0.5 ** float((c - 1 - b) - d0_l)
            mass = 1.0 if witness_mass is None else float(witness_mass[b])
            # The continuation score is 1 - mass * (1 - median). Strip
            # its neutral component before counting positive bridge support.
            l_num += w * (mass - (1.0 - float(orientation[b])))
            l_den += w * mass
            l_mass += mass
            l_used += 1
            if b < prev_tie:
                break
            idx_l -= 1
        # Right flank: exact mirror on >= c (preferring [c, next_tie))
        r_num = r_den = r_mass = 0.0
        r_used = 0
        idx_r = k
        d0_r = int(informative[idx_r]) - c
        while idx_r < len(informative) and r_used < _TIE_FLANK_WITNESSES:
            b = int(informative[idx_r])
            if b >= next_tie and r_used > 0:
                break
            w = 0.5 ** float((b - c) - d0_r)
            mass = 1.0 if witness_mass is None else float(witness_mass[b])
            # The continuation score is 1 - mass * (1 - median). Strip
            # its neutral component before counting positive bridge support.
            r_num += w * (mass - (1.0 - float(orientation[b])))
            r_den += w * mass
            r_mass += mass
            r_used += 1
            if b >= next_tie:
                break
            idx_r += 1
        if l_den > 0.0 and r_den > 0.0:
            # Missing support up to one witness is uninformative about orientation.
            left = 0.5 + min(1.0, l_mass) * (l_num / l_den - 0.5)
            right = 0.5 + min(1.0, r_mass) * (r_num / r_den - 0.5)
            value = min(left, right)
            if value >= tau_s:
                out.add(int(c))
    return out


def _bridged_framed_ties(framed_pieces, framed_orientation, ties, cut_set, piece_breaks, tau_s, witness_mass=None):
    """Collect bridged painting ties strictly inside disjoint framed pieces in O(B + ties)."""
    bridged: set[int] = set()
    active = np.zeros(len(framed_orientation), dtype=bool)
    for c in ties:
        if int(c) in cut_set and int(c) not in piece_breaks and 0 <= c < len(active):
            active[int(c)] = True
    if not np.any(active):
        return bridged
    for p_lo, p_hi in framed_pieces:
        shifted = np.flatnonzero(active[p_lo + 1:p_hi]) + 1
        if shifted.size:
            support = None if witness_mass is None else witness_mass[p_lo:p_hi]
            for c_rel in _bridged_ties(shifted, framed_orientation[p_lo:p_hi], tau_s, support):
                bridged.add(p_lo + c_rel)
    return bridged


def compute_parent_state_only(
    model: LabelModel, n: int, ctx: ReleaseInputs, refine: SwitchRefineContext
) -> ParentHomologues:
    """Recompute only compact ParentHomologues for an ancestor whose SampleRelease was resumed from memo."""
    S = model.S
    tables = release_tables(model, n)
    em, T0, T1, TG = tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition
    flips = sample_flips(model, n, ctx)
    alpha, beta = kernels.chain_messages(em, T0, T1, TG)
    post = kernels.posterior_bins(alpha, beta)
    # Free-free slots (kinds == (0, 0)) map identity slot_label(0, ..., s) == s; reuse post without a 29 MiB copy.
    gposts = post if not bool(np.any(tables.kinds == 1)) else label_pair_posterior(post, tables.labels0, tables.labels1, S)
    eps_rel = float(ctx.robust_epsilon if ctx.release_epsilon is None else ctx.release_epsilon)
    _, _, parent_state = refine_sample_posteriors(
        model, n, tables, alpha, beta, post, gposts, flips, ctx.site_bin, ctx.site_alleles,
        ctx.site_gl, ctx.site_cohort, eps_rel, ctx.allele_misread, refine, yield_ctx=ctx.yield_ctx,
        return_zones=False,
    )
    assert parent_state is not None
    return parent_state


def release_sample_with_refine(
    model: LabelModel,
    n: int,
    ctx: ReleaseInputs,
    *,
    refine: SwitchRefineContext | None = None,
    map_work=None,
) -> tuple[SampleRelease, ParentHomologues | None]:
    """One sample's release over the component's released sites, optionally applying post-solve switch-zone refinement.

    When ``refine`` is supplied, propagates parent homologue uncertainty (B1) and localises switch zones at site
    resolution (AB_cap) using ``ctx.release_epsilon`` (or ``ctx.robust_epsilon``), releasing all large intermediate
    arrays before returning ``(SampleRelease, ParentHomologues | None)``.
    """
    config = ctx.config
    windowed = ctx.windowed
    tau_g, tau_p, tau_s = config.genotype_posterior, config.phase_posterior, config.set_posterior
    eps_rel = float(ctx.robust_epsilon if ctx.release_epsilon is None else ctx.release_epsilon)
    B, S = model.B, model.S
    kinds = model.kinds(n)
    anchored_by_parent = bool(np.any(kinds == 1))
    children = len(model.child_tracks[n])
    gauge = not anchored_by_parent and children == 0
    forced = ctx.break_bins
    site_bin = ctx.site_bin
    alleles = ctx.site_alleles
    gl = ctx.site_gl
    cohort = ctx.site_cohort
    flips = sample_flips(model, n, ctx)
    # Posterior anchor evidence can disagree with every decoded bin. An
    # empty anchor set is handled by the ordinary interval search.
    partitioned = gauge
    framed = not anchored_by_parent and children > 0
    tables = em = T0 = T1 = TG = labs0 = labs1 = None
    alpha = beta = post = None
    chain_source: _DenseChain | _CheckpointedChain | None = None
    chain: np.ndarray | None = None
    if not (partitioned or framed) and refine is None and B > _CHAIN_CHECKPOINT_MIN_B:
        gposts, raw_chain = kernels.forward_backward_stream(
            n, kinds, model.parents(n), model.E, model.X, model.V, model.par,
            model.release_desc[n], model.child_tracks[n], np.full_like(model.mark, -1),
            S, model.lstay, model.lmove, model.mstay, model.mmove,
            model.ain, model.astay, model.bout, model.init_copy, model.init_bottom, model.ldest,
            bool(ctx.chain), model.bstay,
        )
        chain = raw_chain if ctx.chain else None
    else:
        tables = release_tables(model, n)
        em, T0, T1, TG = tables.emissions, tables.transition0, tables.transition1, tables.gauge_transition
        labs0, labs1 = tables.labels0, tables.labels1
        if (partitioned or framed) and refine is None and B > _CHAIN_CHECKPOINT_MIN_B:
            chk_a, chk_b, post, stride = kernels.chain_checkpoints(em, T0, T1, TG)
            chain_source = _CheckpointedChain(chk_a, chk_b, int(stride), em, T0, T1, TG)
        elif partitioned or framed or refine is not None:
            # The anchored posteriors and switch-zone refinement below reuse the unanchored chain's messages.
            alpha, beta = kernels.chain_messages(em, T0, T1, TG)
            post = kernels.posterior_bins(alpha, beta)
            if partitioned or framed:
                chain_source = _DenseChain(alpha, beta)
        else:
            post = kernels.forward_backward(em, T0, T1, TG, -1, np.ones((1, 1), dtype=np.bool_))
        # Free-free slots (not anchored_by_parent) satisfy slot_label == s; reuse post directly (unmutated below).
        gposts = post if not anchored_by_parent else label_pair_posterior(post, labs0, labs1, S)
        if ctx.chain:
            chain = np.full((2, 2, B), np.nan, dtype=np.float64)
            for k in (0, 1):
                if kinds[k] == 1:
                    source = post.sum(axis=2 - k)  # [B, n_k]: homologue k's state marginal
                    chain[k, 0] = source[:, 0]
                    chain[k, 1] = source[:, 1]
    # Windows contain complete bins, so every output slice and median is independent.
    windows = (
        tuple(site_windows(site_bin, window=RELEASE_WINDOW))
        if windowed or map_work is not None
        else ((0, len(site_bin)),)
    )
    shared = ctx.shared_windows
    yctx = ctx.yield_ctx
    y_active = yctx is not None and yctx.corrected[n] < 1.0
    if y_active:
        y_slot = yctx.table.site_slot
        y_rho = yctx.table.state_rho
        y_counts = yctx.counts_active[n]
        y_err = float(yctx.error[n])
        y_het = float(yctx.het[n])
        y_inv = yctx.inverse

    def _window_alleles_flips(left, right):
        if left == 0 and right == len(site_bin):
            return alleles, flips
        win = None if shared is None else shared.get((left, right))
        if win is None:
            win = (np.ascontiguousarray(alleles[:, left:right]), np.ascontiguousarray(flips[0][:, left:right]))
        return win[0], (
            win[1],
            np.ascontiguousarray(flips[1][:, left:right]),
            np.ascontiguousarray(flips[2][:, left:right]),
        )

    def _patch_yield(out, post_arr, loc_bin, al_arr, gl_arr, law_arr, fl_tuple, lo_s, hi_s, eps_val=eps_rel):
        patch_site_posteriors_yield(
            out, post_arr, loc_bin, al_arr, gl_arr, law_arr, eps_val, fl_tuple, ctx.allele_misread,
            y_slot[lo_s:hi_s], y_rho, y_counts, y_err, y_het, y_inv,
            corrected=float(yctx.corrected[n]),
        )

    def ordered_cuts(cuts):
        # Fixed-width integer radix sort preserves the canonical bin order.
        return np.sort(np.fromiter(cuts, dtype=np.int64), kind="stable").tolist()

    cuts = ordered_cuts({int(b) for b in forced if 0 < b < B})
    set_breaks: list[int] = []
    frame_breaks: tuple[int, ...] = ()
    framed_orientation: np.ndarray | None = None
    framed_pieces: list[tuple[int, int]] = []
    if partitioned or framed:
        het_conf = 1.0 - np.einsum("bxx->b", gposts)  # P(the label pair is heterozygous)
        # Test candidate anchors and continuation bins directly on posterior het_conf rather than discrete MAP (D10-19).
        candidates = np.flatnonzero(het_conf >= tau_p)  # ascending
        het_test_bins = np.flatnonzero(het_conf >= tau_g)
        site_offsets = np.r_[0, np.cumsum(np.bincount(site_bin, minlength=B))]
        het_offsets = np.r_[0, np.cumsum(het_conf >= tau_g)]
        n_het_sites = np.zeros(B, dtype=np.float64)
        tau_lo = max(0.5, 1.0 - 10.0 * (1.0 - float(tau_g)))
        tau_span = max(float(tau_g) - tau_lo, 1e-12)
        if len(site_bin) > 0 and len(candidates) > 0:
            def _count_het_window(bounds):
                left, right = bounds
                if right <= left:
                    return
                bins_w = site_bin[left:right]
                first_b, last_b = int(bins_w[0]), int(bins_w[-1]) + 1
                law_0 = dosage_window(None, left, right)
                label_only = _site_posteriors(
                    gposts, site_bin, alleles, gl, law_0, 0.0, flips, left, right,
                    shared=shared, allele_misread=ctx.allele_misread,
                )
                if y_active and bool(np.any(y_slot[left:right] >= 0)):
                    win_al, win_fl = _window_alleles_flips(left, right)
                    _patch_yield(label_only, gposts, bins_w, win_al, gl[left:right], law_0, win_fl, left, right, 0.0)
                # C^1 smoothstep witness weight over [tau_lo, tau_g] avoids +/-1 integer anchor jumps (D10-18).
                het_prob = label_only[1] + label_only[2]
                u = np.clip((het_prob - tau_lo) / tau_span, 0.0, 1.0)
                het_weight = u * u * (3.0 - 2.0 * u)
                if np.any(het_weight > 0.0):
                    n_het_sites[first_b:last_b] = np.bincount(
                        bins_w - first_b, weights=het_weight, minlength=last_b - first_b
                    )

            if map_work is not None and len(windows) > 1:
                map_work(_count_het_window, windows)
            else:
                for bounds in windows:
                    _count_het_window(bounds)
        if S >= 2 and B > 0:
            iu, iv = np.triu_indices(S, 1)
            pair_dom = np.empty(B, dtype=np.float64)
            for b0 in range(0, B, _PAIR_DOM_CHUNK):
                b1 = min(B, b0 + _PAIR_DOM_CHUNK)
                gp_c = gposts[b0:b1]
                pair_dom[b0:b1] = (gp_c[:, iu, iv] + gp_c[:, iv, iu]).max(axis=1)
        else:
            pair_dom = np.zeros(B, dtype=np.float64)
        n0, n1, G = em.shape[1:]
        advance = max(1, RELEASE_ADVANCE_TERMS // (n0 * n1 * (n0 + n1) * G))
        all_true = np.ones((n0, n1), dtype=np.bool_)

        def anchored(first, messages, lo, hi):
            """Label-pair posteriors [hi - lo, S, S] of the bins [lo, hi) of the anchored chain from its forward
            (``first``) and backward (``messages``) messages there."""
            return label_pair_posterior(kernels.posterior_bins(first, messages), labs0[lo:hi], labs1[lo:hi], S)

        anchor_index = _AnchorIndex(candidates, het_conf, n_het_sites, pair_dom)

        def _best_anchor(lo, hi):
            return anchor_index.best(lo, hi, model.reverse)

    if partitioned:
        posts = np.zeros((B, S, S))  # bins of a partition without an anchor: no phase

        def partition(bounds):
            # Hard cuts fix independent release intervals. Within each sub-interval [lo, hi), anchor from the
            # strongest-information candidate bin and expand symmetrically both right (forward_from) and left
            # (backward_to) until the continuation test fails on either side, pushing remaining sub-intervals
            # onto a stack (B-224).
            start0, hard0 = bounds
            assert chain_source is not None
            cursor = chain_source.cursor()
            breaks = [start0] if start0 > 0 else []
            stack = [(start0, hard0)]
            while stack:
                lo_iv, hi_iv = stack.pop()
                if lo_iv >= hi_iv:
                    continue
                anchor = _best_anchor(lo_iv, hi_iv)
                if anchor < 0:
                    continue
                first_site, end_site = site_offsets[anchor:anchor + 2]
                mask = anchor_mask(gposts[anchor], labs0[anchor], labs1[anchor], alleles[:, first_site:end_site])
                anc_beta = cursor.beta_at(anchor)
                last_r, last_bwd, cur_mask = _gauge_messages(
                    cursor.alpha_at(anchor), anc_beta, mask, labs0[anchor], labs1[anchor]
                )
                posts[anchor] = anchored(last_r[None], anc_beta[None], anchor, anchor + 1)[0]

                # Expand RIGHT from anchor + 1 up to hi_iv
                right_stop = hi_iv
                cur_lo = anchor + 1
                last_fwd = last_r
                width = 1
                while cur_lo < hi_iv:
                    cur_hi = min(hi_iv, cur_lo + width)
                    forward = kernels.forward_from(last_fwd, em, T0, T1, TG, cur_lo, cur_hi)
                    lp = anchored(forward, cursor.beta_slice(cur_lo, cur_hi), cur_lo, cur_hi)
                    orientation = _piece_orientation(
                        lp, site_bin, alleles, gl, flips, tau_g, cur_lo, cur_hi, windowed, ctx.allele_misread,
                        yield_ctx=yctx, sample=n, site_offsets=site_offsets,
                    )
                    tested = het_test_bins[het_offsets[cur_lo]:het_offsets[cur_hi]]
                    failing = next(
                        (int(b) for b in tested if orientation[b - cur_lo] < tau_s), None
                    )
                    if failing is not None:
                        posts[cur_lo:failing] = lp[: failing - cur_lo]
                        right_stop = failing
                        break
                    posts[cur_lo:cur_hi] = lp
                    cur_lo, last_fwd = cur_hi, forward[-1]
                    width = min(advance, 2 * width)

                # Expand LEFT from anchor down to lo_iv
                left_stop = lo_iv
                cur_hi = anchor
                width = 1
                while cur_hi > lo_iv:
                    cur_lo = max(lo_iv, cur_hi - width)
                    backward = kernels.backward_to(last_bwd, em, T0, T1, TG, cur_lo, cur_hi, cur_mask)
                    lp = anchored(cursor.alpha_slice(cur_lo, cur_hi), backward, cur_lo, cur_hi)
                    orientation = _piece_orientation(
                        lp, site_bin, alleles, gl, flips, tau_g, cur_lo, cur_hi, windowed, ctx.allele_misread,
                        yield_ctx=yctx, sample=n, site_offsets=site_offsets,
                    )
                    tested = het_test_bins[het_offsets[cur_lo]:het_offsets[cur_hi]]
                    failing = next(
                        (int(b) for b in tested[::-1] if orientation[b - cur_lo] < tau_s),
                        None,
                    )
                    if failing is not None:
                        posts[failing + 1 : cur_hi] = lp[failing + 1 - cur_lo :]
                        left_stop = failing + 1
                        break
                    posts[cur_lo:cur_hi] = lp
                    cur_hi, last_bwd, cur_mask = cur_lo, backward[0], all_true
                    width = min(advance, 2 * width)

                if right_stop < hi_iv:
                    breaks.append(right_stop)
                    stack.append((right_stop, hi_iv))
                if left_stop > lo_iv:
                    breaks.append(left_stop)
                    stack.append((lo_iv, left_stop))
            return ordered_cuts(breaks)

        boundaries = [0, *cuts, B]
        intervals = list(zip(boundaries[:-1], boundaries[1:], strict=True))
        released = (
            map_work(partition, intervals)
            if map_work is not None and len(intervals) > 1
            else [partition(bounds) for bounds in intervals]
        )
        set_breaks = [edge for interval in released for edge in interval]
        frame_breaks = tuple(set_breaks)
    elif framed:
        # Relative to the frame at each sub-interval's strongest anchor; ties do not bound an interval (the children's
        # chains orient the sample across them, and _bridged_ties decides which ties stay breaks). Bidirectional stack
        # re-anchoring matches ``partitioned`` so chromosome reversal is symmetric and an uncertain interior region
        # (e.g. across a protected interval or weak-child flank) starts a fresh phase set instead of collapsing the
        # remainder of the interval (M-B14, A29-B01, A37-03).
        posts = gposts.copy()  # an interval without an anchor keeps the unconditioned posterior
        framed_orientation = np.full(B, np.nan)
        witness_mass = np.zeros(B) if len(ctx.tie_bins) else None
        tie_cuts = {int(b) for b in ctx.tie_bins}
        non_tie = [c for c in cuts if c not in tie_cuts]
        boundaries = [0, *non_tie, B]

        def framed_interval(bounds):
            start0, hard0 = bounds
            assert chain_source is not None
            cursor = chain_source.cursor()
            breaks = [start0] if start0 > 0 else []
            pieces: list[tuple[int, int]] = []
            stack = [(start0, hard0)]
            while stack:
                lo_iv, hi_iv = stack.pop()
                if lo_iv >= hi_iv:
                    continue
                anchor = _best_anchor(lo_iv, hi_iv)
                if anchor < 0:
                    continue
                first_site, end_site = site_offsets[anchor:anchor + 2]
                w_maj = frame_weights(gposts[anchor], labs0[anchor], labs1[anchor], alleles[:, first_site:end_site])
                w_min = np.clip(1.0 - w_maj, 0.0, 1.0)
                mask_maj = np.ascontiguousarray(w_maj > 0.0, dtype=np.bool_)
                mask_min = np.ascontiguousarray(w_min > 0.0, dtype=np.bool_)
                with np.errstate(divide="ignore"):
                    log_w_maj = np.where(mask_maj, np.log(np.maximum(w_maj, 1e-300)), kernels.NEG)
                    log_w_min = np.where(mask_min, np.log(np.maximum(w_min, 1e-300)), kernels.NEG)
                anc_alpha = cursor.alpha_at(anchor)
                anc_beta = cursor.beta_at(anchor)
                last_maj = np.ascontiguousarray(
                    np.where(mask_maj[:, :, None] & (anc_alpha > -1e290), anc_alpha + log_w_maj[:, :, None], kernels.NEG)
                )
                z_maj = float(np.logaddexp.reduce((last_maj + anc_beta).ravel()))
                has_minor = bool(mask_min.any())
                last_min = None
                weight = 1.0
                if has_minor:
                    last_min = np.ascontiguousarray(
                        np.where(
                            mask_min[:, :, None] & (anc_alpha > -1e290), anc_alpha + log_w_min[:, :, None], kernels.NEG
                        )
                    )
                    z_min = float(np.logaddexp.reduce((last_min + anc_beta).ravel()))
                    if not np.isfinite(z_min):
                        has_minor = False
                    elif not np.isfinite(z_maj):
                        weight = 0.0
                    else:
                        weight = 1.0 / (1.0 + np.exp(min(700.0, z_min - z_maj)))

                def _mix(maj_p, min_p):
                    return weight * maj_p + (1.0 - weight) * min_p.transpose(0, 2, 1)

                anc_p = anchored(last_maj[None], anc_beta[None], anchor, anchor + 1)
                if has_minor:
                    anc_min = anchored(last_min[None], anc_beta[None], anchor, anchor + 1)
                    anc_p = _mix(anc_p, anc_min)
                posts[anchor] = anc_p[0]
                framed_orientation[anchor : anchor + 1] = _piece_orientation(
                    anc_p, site_bin, alleles, gl, flips, tau_g, anchor, anchor + 1, windowed, ctx.allele_misread,
                    yield_ctx=yctx, sample=n, site_offsets=site_offsets, witness_mass=witness_mass,
                )

                # Expand RIGHT from anchor + 1 up to hi_iv
                right_stop = hi_iv
                cur_lo = anchor + 1
                fwd_maj_prev = last_maj
                fwd_min_prev = last_min
                width = 1
                while cur_lo < hi_iv:
                    cur_hi = min(hi_iv, cur_lo + width)
                    fwd_maj = kernels.forward_from(fwd_maj_prev, em, T0, T1, TG, cur_lo, cur_hi)
                    beta_sl = cursor.beta_slice(cur_lo, cur_hi)
                    lp = anchored(fwd_maj, beta_sl, cur_lo, cur_hi)
                    if has_minor:
                        fwd_min = kernels.forward_from(fwd_min_prev, em, T0, T1, TG, cur_lo, cur_hi)
                        lp = _mix(lp, anchored(fwd_min, beta_sl, cur_lo, cur_hi))
                    orient_chunk = _piece_orientation(
                        lp, site_bin, alleles, gl, flips, tau_g, cur_lo, cur_hi, windowed, ctx.allele_misread,
                        yield_ctx=yctx, sample=n, site_offsets=site_offsets, witness_mass=witness_mass,
                    )
                    tested = het_test_bins[het_offsets[cur_lo]:het_offsets[cur_hi]]
                    failing = next(
                        (int(b) for b in tested if orient_chunk[b - cur_lo] < tau_s), None
                    )
                    if failing is not None:
                        posts[cur_lo:failing] = lp[: failing - cur_lo]
                        framed_orientation[cur_lo:failing] = orient_chunk[: failing - cur_lo]
                        right_stop = failing
                        break
                    posts[cur_lo:cur_hi] = lp
                    framed_orientation[cur_lo:cur_hi] = orient_chunk
                    cur_lo = cur_hi
                    fwd_maj_prev = fwd_maj[-1]
                    if has_minor:
                        fwd_min_prev = fwd_min[-1]
                    width = min(advance, 2 * width)

                # Expand LEFT from anchor down to lo_iv
                left_stop = lo_iv
                cur_hi = anchor
                bwd_maj_prev = np.ascontiguousarray(
                    np.where(mask_maj[:, :, None] & (anc_beta > -1e290), anc_beta + log_w_maj[:, :, None], kernels.NEG)
                )
                bwd_min_prev = (
                    np.ascontiguousarray(
                        np.where(
                            mask_min[:, :, None] & (anc_beta > -1e290), anc_beta + log_w_min[:, :, None], kernels.NEG
                        )
                    )
                    if has_minor
                    else anc_beta
                )
                cur_mask_maj = mask_maj
                cur_mask_min = mask_min
                width = 1
                while cur_hi > lo_iv:
                    cur_lo = max(lo_iv, cur_hi - width)
                    bwd_maj = kernels.backward_to(bwd_maj_prev, em, T0, T1, TG, cur_lo, cur_hi, cur_mask_maj)
                    alpha_sl = cursor.alpha_slice(cur_lo, cur_hi)
                    lp = anchored(alpha_sl, bwd_maj, cur_lo, cur_hi)
                    if has_minor:
                        bwd_min = kernels.backward_to(bwd_min_prev, em, T0, T1, TG, cur_lo, cur_hi, cur_mask_min)
                        lp = _mix(lp, anchored(alpha_sl, bwd_min, cur_lo, cur_hi))
                    orient_chunk = _piece_orientation(
                        lp, site_bin, alleles, gl, flips, tau_g, cur_lo, cur_hi, windowed, ctx.allele_misread,
                        yield_ctx=yctx, sample=n, site_offsets=site_offsets, witness_mass=witness_mass,
                    )
                    tested = het_test_bins[het_offsets[cur_lo]:het_offsets[cur_hi]]
                    failing = next(
                        (int(b) for b in tested[::-1] if orient_chunk[b - cur_lo] < tau_s),
                        None,
                    )
                    if failing is not None:
                        posts[failing + 1 : cur_hi] = lp[failing + 1 - cur_lo :]
                        framed_orientation[failing + 1 : cur_hi] = orient_chunk[failing + 1 - cur_lo :]
                        left_stop = failing + 1
                        break
                    posts[cur_lo:cur_hi] = lp
                    framed_orientation[cur_lo:cur_hi] = orient_chunk
                    cur_hi = cur_lo
                    bwd_maj_prev = bwd_maj[0]
                    cur_mask_maj = all_true
                    if has_minor:
                        bwd_min_prev = bwd_min[0]
                        cur_mask_min = all_true
                    width = min(advance, 2 * width)

                pieces.append((left_stop, right_stop))
                if right_stop < hi_iv:
                    breaks.append(right_stop)
                    stack.append((right_stop, hi_iv))
                if left_stop > lo_iv:
                    breaks.append(left_stop)
                    stack.append((lo_iv, left_stop))
            return ordered_cuts(breaks), pieces

        intervals = list(zip(boundaries[:-1], boundaries[1:], strict=True))
        released = (
            map_work(framed_interval, intervals)
            if map_work is not None and len(intervals) > 1
            else [framed_interval(bounds) for bounds in intervals]
        )
        set_breaks = [edge for br, _ in released for edge in br]
        framed_pieces = [piece for _, pcs in released for piece in pcs]
        frame_breaks = tuple(set_breaks)
    else:
        posts = gposts
        set_breaks = cuts

    zones: list[tuple[int, int, np.ndarray]] = []
    parent_state: ParentHomologues | None = None
    if refine is not None:
        assert alpha is not None and beta is not None
        prop_bin, zones, parent_state = refine_sample_posteriors(
            model, n, tables, alpha, beta, post, gposts, flips, site_bin, alleles, gl, cohort,
            eps_rel, ctx.allele_misread, refine, yield_ctx=yctx, lazy_zones=True,
        )
        ord_bin = prop_bin if anchored_by_parent else posts
    else:
        prop_bin = gposts
        ord_bin = posts
    # Release block-factor tables, chain messages and state posteriors before site release & transmission_breaks.
    tables = em = T0 = T1 = TG = labs0 = labs1 = alpha = beta = post = chain_source = None
    if not (partitioned or framed) and prop_bin is not gposts and ord_bin is not gposts:
        gposts = None
        posts = None

    ties = ctx.tie_bins
    if framed and len(ties):
        assert framed_orientation is not None
        cut_set = set(cuts)
        piece_breaks = set(set_breaks)
        bridged = _bridged_framed_ties(
            framed_pieces, framed_orientation, ties, cut_set, piece_breaks, tau_s, witness_mass
        )
        unbridged_ties = [int(c) for c in ties if int(c) in cut_set and int(c) not in bridged]
        if unbridged_ties:
            set_breaks = ordered_cuts(piece_breaks | set(unbridged_ties))
            frame_breaks = tuple(set_breaks)

    calls = np.full((len(site_bin), 2), -1, dtype=np.int8)
    undetermined = np.zeros(len(site_bin), dtype=bool)
    scores = np.empty((2, len(site_bin)), dtype=np.float32) if ctx.scores else None

    zone_starts = [s_lo for s_lo, _, _ in zones] if zones else []
    zone_ends = [s_hi for _, s_hi, _ in zones] if zones else []
    if zones:
        starts, ends = np.asarray(windows, np.int64).T
        low = insertion_indices(np.asarray(zone_ends), starts, right=True)
        high = insertion_indices(np.asarray(zone_starts), ends)
        zone_bounds = dict(zip(starts, zip(low, high, strict=True), strict=True))
    orient_cache = (
        build_zone_orient_cache(zones, posts, site_bin, frame_breaks)
        if zones and (partitioned or framed)
        else None
    )

    def release_sites(bounds):
        left, right = bounds
        law = dosage_window(cohort, left, right)
        ordered = _site_posteriors(
            ord_bin, site_bin, alleles, gl, law, eps_rel, flips, left, right, shared=shared, allele_misread=ctx.allele_misread
        )
        # Without an anchored chain the unanchored and ordered release use the same site posteriors.
        genotype = ordered
        if partitioned or framed:
            genotype = _site_posteriors(
                prop_bin, site_bin, alleles, gl, law, eps_rel, flips, left, right, shared=shared, allele_misread=ctx.allele_misread
            )
        if y_active and bool(np.any(y_slot[left:right] >= 0)):
            win_al, win_fl = _window_alleles_flips(left, right)
            win_bin = site_bin[left:right]
            win_gl = gl[left:right]
            _patch_yield(ordered, ord_bin, win_bin, win_al, win_gl, law, win_fl, left, right)
            if genotype is not ordered:
                _patch_yield(genotype, prop_bin, win_bin, win_al, win_gl, law, win_fl, left, right)
        if zones:
            z_lo, z_hi = zone_bounds[left]
            flips_all, own_state, own_flip = flips
            for s_lo, s_hi, z_gp in zones[z_lo:z_hi]:
                ov_lo = max(left, s_lo)
                ov_hi = min(right, s_hi)
                if ov_hi <= ov_lo:
                    continue
                is_dense_zone = isinstance(z_gp, np.ndarray)
                step = ov_hi - ov_lo if is_dense_zone else max(1, int(z_gp.chunk_size))
                sub_lo = ov_lo
                while sub_lo < ov_hi:
                    sub_hi = ov_hi if is_dense_zone else min(ov_hi, s_lo + ((sub_lo - s_lo) // step + 1) * step)
                    w_ov = sub_hi - sub_lo
                    idx = np.arange(w_ov, dtype=np.int64)
                    z_slice = np.require(z_gp[sub_lo - s_lo : sub_hi - s_lo], dtype=np.float64, requirements=("C", "W"))
                    al_ov = np.require(alleles[:, sub_lo:sub_hi], dtype=np.int8, requirements=("C", "W"))
                    gl_ov = np.require(gl[sub_lo:sub_hi], dtype=np.float32, requirements=("C", "W"))
                    lw_ov = np.require(law[sub_lo - left : sub_hi - left], dtype=np.float64, requirements=("C", "W"))
                    fl_ov = np.require(flips_all[:, sub_lo:sub_hi], dtype=np.float64, requirements=("C", "W"))
                    os_ov = np.require(own_state[:, sub_lo:sub_hi], dtype=np.int64, requirements=("C", "W"))
                    of_ov = np.require(own_flip[:, sub_lo:sub_hi], dtype=np.float64, requirements=("C", "W"))
                    out_g = kernels.site_posteriors(
                        z_slice, idx, al_ov, gl_ov, lw_ov, eps_rel, fl_ov, os_ov, of_ov, ctx.allele_misread
                    )
                    ov_has_yield = y_active and bool(np.any(y_slot[sub_lo:sub_hi] >= 0))
                    if ov_has_yield:
                        _patch_yield(out_g, z_slice, idx, al_ov, gl_ov, lw_ov, (fl_ov, os_ov, of_ov), sub_lo, sub_hi)
                    dst = slice(sub_lo - left, sub_hi - left)
                    genotype[:, dst] = out_g
                    if partitioned or framed:
                        z_ord = orient_zone_slice_from_posts(
                            z_slice, posts, site_bin[sub_lo:sub_hi], frame_breaks, _cache=orient_cache
                        )
                        out_o = kernels.site_posteriors(
                            z_ord, idx, al_ov, gl_ov, lw_ov, eps_rel, fl_ov, os_ov, of_ov, ctx.allele_misread
                        )
                        if ov_has_yield:
                            _patch_yield(out_o, z_ord, idx, al_ov, gl_ov, lw_ov, (fl_ov, os_ov, of_ov), sub_lo, sub_hi)
                        ordered[:, dst] = out_o
                    sub_lo = sub_hi
        kernels.site_calls(
            genotype, ordered, tau_g, tau_p, calls[left:right], undetermined[left:right],
            None if scores is None else scores[:, left:right],
        )

    if map_work is not None and len(windows) > 1:
        map_work(release_sites, windows)
    else:
        for bounds in windows:
            release_sites(bounds)
    prop_bin = ord_bin = posts = gposts = zones = orient_cache = None  # type: ignore[assignment]
    passage_cuts = transmission_breaks(model, n, ctx, flips)
    if passage_cuts:
        cut_bins = np.zeros(B, dtype=bool)
        cut_bins[set_breaks] = True
        cut_bins[list(passage_cuts)] = True
        set_breaks = np.flatnonzero(cut_bins).tolist()
    return SampleRelease(calls, undetermined, tuple(set_breaks), scores, chain), parent_state


def release_sample(model: LabelModel, n: int, ctx: ReleaseInputs, *, map_work=None) -> SampleRelease:
    """One sample's release over the component's released sites.

    ctx: site_bin int64 [m] (bin of each site), site_alleles int8 [S, m] (painting-state alleles at the sites),
    site_gl float32 [m, 3] (this sample's genotype likelihoods at the sites), break_bins (this sample's painting tie
    boundaries and withheld junction joins, as bins), tie_bins (optional: the painting tie boundaries among break_bins
    that are not withheld junction joins), config; the solve's allele uncertainty (allele_evidence.py):
    allele_evidence float64 [S, m] (E), flips float64 [S, m] (d of every state from E), logit_prior, robust_epsilon,
    and excluded (this sample is kept out of the founder evidence).
    Returns a SampleRelease with calls int8[m,2], undetermined bool[m], sorted
    set-break bins, optional float32[2,m] reporting scores and optional
    float64[2,2,B] source probabilities. Free-homologue chains are NaN. Inputs
    are borrowed; arrays in the returned record are owned by this sample call.
    The optional ordered map runs independent hard-cut intervals and final site
    windows. Each item writes only its own bins and uses full-chain posteriors.
    """
    return release_sample_with_refine(model, n, ctx, refine=None, map_work=map_work)[0]


__all__ = [
    "ReleaseInputs",
    "compute_parent_state_only",
    "release_tables",
    "label_pair_posterior",
    "sample_flips",
    "release_sample",
    "release_sample_with_refine",
    "bin_orientation",
    "anchor_mask",
    "frame_mask",
]
