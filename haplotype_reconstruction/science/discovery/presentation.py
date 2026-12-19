"""The canonical presentation of one discovery block: the allele coding of every site and the direction of the sites.

Owns: BlockPresentation, its rule (block_presentation) and the maps into the search's presentation (present) and
back to the input's (restore).
Must not: fit, score or select panels, read storage, the environment or a clock, or log.
Method: docs/methods/discovery.md, unit di01.
Identity: a function of the block's evidence and sample names only: genotype likelihoods, observed mask, canonical
sample order and, where a site carries no allele-specific evidence at all, the contig's supplied coding.

Which allele a VCF calls REF and in which direction a chromosome is written are not information about the cross. The
block search has conventions that read both: "low" and "high" dosage at a tied cell, the at-half defaults of the
population rows, and every content order (rows in lexicographic order of their 0/1 content from the first site,
panels and seeds by their bytes), which sets the usage-tie schedules and which members of an overlarge tied class are
admitted. Rather than give each convention its own invariant key, the search runs on a presentation of the block
that is itself determined by the evidence, exactly as it already runs in the canonical sample order:

* Allele coding. A site's cohort lean is the mean over its observed cells of the cell lean
  (residual_births.allele_lean: the cell's expected ALT-allele fraction minus 1/2, exactly negated by an exchange of
  its alleles), summed exactly. Above HALF_BAND the input's ALT allele is the cohort-major allele and the search codes
  it as 0; below -HALF_BAND the input coding stands. A balanced site (within HALF_BAND, the ``probability`` quantum)
  is coded so that the first sample in canonical order whose own lean exceeds HALF_BAND in size, failing that the
  first with any lean, leans to allele 0. A site at which no cell distinguishes the alleles (every lean exactly 0)
  is the same data in both codings; it keeps the contig's supplied coding, and no call is released at it (restore).
* Site direction. The per-site keys (observed cells, |summed lean|) depend neither on the allele coding nor on the
  sample order. If their sequence differs from its reverse, the sites are read in the direction whose sequence is
  lexicographically smaller. If it is a palindrome, the first sample in canonical order whose coded evidence row
  (observed flag and the three likelihoods of every site) differs from its mirror image decides, the smaller reading
  first. Evidence that is its own mirror image keeps the input order. The choice of direction is an arbitrary
  convention (``discovery.direction``, reversed with the conventions); the major allele as 0 is not: it makes "low"
  at an unobserved cell the cohort-major homozygote.

Exchanging the alleles of any subset of sites, or mirroring the block, therefore presents bit-identical arrays to
the search, and the block's result is the exchanged or mirrored result by construction. Cost: O(N L).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ...contracts.discovery import DiscoveredBlock
from ...contracts.roles import record_field
from ...core.ties import rev, run_sample_order
from .residual_births import HALF_BAND, allele_lean, sample_sum

__all__ = ["BlockPresentation", "block_presentation"]


def _exchange(values: np.ndarray, exchanged: np.ndarray) -> np.ndarray:
    """A C-contiguous copy of float[N, L, G] values with the last axis reversed at the ``exchanged`` sites (G = 3
    genotype likelihoods, or the 2 homozygote shares of the cohort law)."""
    out = np.array(values, order="C", copy=True)
    if exchanged.any():
        out[:, exchanged] = out[:, exchanged, ::-1]
    return out


def _complement(calls: np.ndarray, exchanged: np.ndarray) -> np.ndarray:
    """int8[K, L] binary alleles complemented at the ``exchanged`` sites; withheld calls (-1) stay withheld."""
    calls = np.asarray(calls, dtype=np.int8)
    return np.where(exchanged[None, :] & (calls >= 0), 1 - calls, calls).astype(np.int8)


def _reversed(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(values[:, ::-1])


@dataclass(frozen=True)
class BlockPresentation:
    """How the search reads one block. ``exchanged`` bool[L] (input site order): the discovery sites whose input ALT
    allele the search codes as 0. ``unoriented`` bool[L] (input site order): the sites at which no cell distinguishes
    the alleles; their coding is the supplied one and no call is released at them. ``reversed_sites``: the search
    reads the discovery sites last to first."""

    exchanged: np.ndarray = record_field("state", axes=("L",), units="flag", dtype="bool")
    unoriented: np.ndarray = record_field("state", axes=("L",), units="flag", dtype="bool")
    reversed_sites: bool = record_field("state", axes=(), units="flag", dtype="bool")

    def present(
        self,
        likelihoods: np.ndarray,
        observed: np.ndarray,
        cohort: np.ndarray | None = None,
        intervals: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """The block as the search reads it: float64[N, L, 3] likelihoods and float64[N, L, 2] cohort homozygote
        shares (q0, q2; or None) with their allele axis reversed at the exchanged sites, bool[N, L] observed, and
        float64[L - 1] Morgans between adjacent sites (or None), all in the search's site order. New C-contiguous
        arrays; the inputs are unchanged."""
        likelihoods = _exchange(np.asarray(likelihoods, dtype=np.float64), self.exchanged)
        observed = np.ascontiguousarray(observed, dtype=np.bool_)
        cohort = None if cohort is None else _exchange(np.asarray(cohort, dtype=np.float64), self.exchanged)
        intervals = None if intervals is None else np.ascontiguousarray(intervals, dtype=np.float64)
        if self.reversed_sites:
            likelihoods, observed = _reversed(likelihoods), _reversed(observed)
            cohort = None if cohort is None else _reversed(cohort)
            intervals = None if intervals is None else np.ascontiguousarray(intervals[::-1])
        return likelihoods, observed, cohort, intervals

    def sites(self, values: np.ndarray) -> np.ndarray:
        """A per-site array of the block ([L] positions or masks) in the search's site order."""
        values = np.asarray(values)
        return np.ascontiguousarray(values[::-1]) if self.reversed_sites else values

    def restore(self, product: DiscoveredBlock, positions: np.ndarray, kept: np.ndarray) -> DiscoveredBlock:
        """The product of a search on the presented block, in the input's site order and allele coding.

        ``positions`` int64[L_block] and ``kept`` bool[L_block] are the block's own (input order). Sites return to the
        input order; alleles, ALT probabilities and tied panels are complemented at the exchanged sites. Founder
        rows keep the search's order, so row i is the same founder in every labelling and direction of the input.

        No call is released at an unoriented site (call -1, ALT probability 1/2): every cell there has the same
        likelihood for a genotype and its complement, so a panel and the panel with that column complemented fit
        the block equally, and which of the two the search holds is a convention of the supplied coding. The binary
        ``latent`` placeholder there keeps that convention (it records which founders differ, not which is ALT).
        """
        kept = np.ascontiguousarray(kept, dtype=np.bool_)
        on_block = np.zeros(len(kept), dtype=np.bool_)
        on_block[kept] = self.exchanged
        withheld = np.zeros(len(kept), dtype=np.bool_)
        withheld[kept] = self.unoriented
        back = _reversed if self.reversed_sites else np.asarray
        probability = back(product.alt_probability)
        probability = np.where(on_block[None, :], 1.0 - probability, probability)
        probability[:, withheld] = 0.5
        calls = _complement(back(product.calls), on_block)
        calls[:, withheld] = -1
        return replace(
            product,
            positions=np.ascontiguousarray(positions, dtype=np.int64),
            kept=kept,
            latent=_complement(back(product.latent), self.exchanged),
            calls=calls,
            alt_probability=probability,
            support=np.ascontiguousarray(back(product.support)),
            latent_unknown=None if product.latent_unknown is None else np.ascontiguousarray(back(product.latent_unknown)),
            tied_panels=tuple(_complement(back(panel), self.exchanged) for panel in product.tied_panels),
            tied_unknown=tuple(np.ascontiguousarray(back(unknown)) for unknown in product.tied_unknown),
        )


def block_presentation(
    likelihoods: np.ndarray,
    observed: np.ndarray,
    *,
    sample_ids: tuple[str, ...] | None = None,
    supplied_exchange: bool = False,
    intervals: np.ndarray | None = None,
    cohort: np.ndarray | None = None,
    reverse: bool = False,
    keep: tuple[str, ...] = (),
) -> BlockPresentation:
    """The canonical presentation of a block's discovery sites (see the module docstring).

    ``likelihoods`` float64[N, L, 3] genotype likelihoods at face value (unobserved cells exactly 1/3), ``observed``
    bool[N, L]; ``sample_ids``: the samples' names (None: the rows are already in canonical order);
    ``supplied_exchange``: the coding of a site without any allele-specific evidence (the contig's
    ``search_alleles_reversed``); ``intervals``: optional float64[L - 1] Morgans between adjacent sites; ``cohort``:
    optional float64[N, L, 2] cohort homozygote shares (used to break site-direction ties on palindromic-GL blocks).
    ``reverse``, ``keep``: the convention reversal (canonical sample order and the ``discovery.direction`` convention).
    Mutates nothing.
    """
    likelihoods = np.asarray(likelihoods, dtype=np.float64)
    observed = np.asarray(observed, dtype=np.bool_)
    cohort_arr = None if cohort is None else np.asarray(cohort, dtype=np.float64)
    n_sites = observed.shape[1]
    if sample_ids is not None:
        order = run_sample_order(sample_ids, reverse=reverse)
        likelihoods, observed = likelihoods[order], observed[order]
        if cohort_arr is not None:
            cohort_arr = cohort_arr[order]
    # [N, L] in canonical sample order; an unobserved cell leans to neither allele whatever its stored likelihoods.
    lean = np.ascontiguousarray(np.where(observed, allele_lean(likelihoods), 0.0))
    # Exactly rounded column sums: independent of the sample order and exactly negated by an exchange of the site.
    total = sample_sum(lean)
    count = np.count_nonzero(observed, axis=0)
    cohort_lean = np.divide(total, count, out=np.zeros(n_sites), where=count > 0)
    exchanged = cohort_lean > HALF_BAND
    balanced = np.flatnonzero(np.abs(cohort_lean) <= HALF_BAND)
    if len(balanced) and len(lean):
        columns = lean[:, balanced]
        for band in (HALF_BAND, 0.0):
            # The first sample in canonical order that leans by more than the band; any lean at all only at the
            # sites where no sample passed the band.
            decisive = np.abs(columns) > band
            first = np.argmax(decisive, axis=0)
            found = decisive[first, np.arange(columns.shape[1])]
            exchanged[balanced[found]] = columns[first[found], np.flatnonzero(found)] > 0.0
            balanced, columns = balanced[~found], columns[:, ~found]
    # What is left has no lean in any cell: the same evidence in both codings.
    unoriented = np.zeros(n_sites, dtype=np.bool_)
    unoriented[balanced] = True
    exchanged[balanced] = bool(supplied_exchange)
    # Site direction: the cohort keys first (integers and exactly rounded sums, the same in every allele coding and
    # sample order), then the samples' coded evidence in canonical order, then intervals and coded cohort shares.
    forward = list(zip(count.tolist(), np.abs(total).tolist(), strict=True))
    backward = forward[::-1]
    directed = backward != forward
    reversed_sites = directed and backward < forward
    if not directed:
        cells = np.concatenate((observed[:, :, None].astype(np.float64), _exchange(likelihoods, exchanged)), axis=2)
        mirror = np.ascontiguousarray(cells[:, ::-1])
        differing = np.flatnonzero((cells != mirror).ravel())
        directed = bool(len(differing))
        reversed_sites = directed and bool(mirror.ravel()[differing[0]] < cells.ravel()[differing[0]])
    if not directed and intervals is not None:
        iv = np.ascontiguousarray(intervals, dtype=np.float64)
        iv_rev = np.ascontiguousarray(iv[::-1])
        diff_iv = np.flatnonzero(iv != iv_rev)
        directed = bool(len(diff_iv))
        reversed_sites = directed and bool(iv_rev[diff_iv[0]] < iv[diff_iv[0]])
    if not directed and cohort_arr is not None:
        coh = _exchange(cohort_arr, exchanged)
        coh_rev = np.ascontiguousarray(coh[:, ::-1])
        diff_c = np.flatnonzero((coh != coh_rev).ravel())
        directed = bool(len(diff_c))
        reversed_sites = directed and bool(coh_rev.ravel()[diff_c[0]] < coh.ravel()[diff_c[0]])
    if directed and rev("discovery.direction", reverse=reverse, keep=keep):
        reversed_sites = not reversed_sites
    return BlockPresentation(exchanged=exchanged, unoriented=unoriented, reversed_sites=bool(reversed_sites))
