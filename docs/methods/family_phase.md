# Family phase mechanisms

The complete semantic-unit descriptions are in [phase](./phase.md).

## edge rates

See [FP02](./phase.md#fp02) for the model, decision order, parameters and limits.

## Resumable component work

See [FP23](./phase.md#fp23) for durable solve, canonical sample-batch release and component units, identity binding and stage-owned cleanup. No checkpoint is taken inside a solve.

## Gauge-sample anchors and set witnesses

A sample with neither a linked parent nor children has no family frame, so each of its phase sets is anchored by a
gauge. Homologue 0 carries the label whose panel alleles at the anchor bin best match homologue 0 of the bin's most
probable label pair; ties keep that pair's labels at the ends of their score groups, then follow label index, and a
bin where the pair's alleles never differ uses label order. The set continues while the median orientation certainty
over each heterozygous bin's witness sites stays above `set_posterior`. The statistic reads the release's site model
with no departure: a witness is a site that the candidate label pairs, with their panel-allele flips and the misread
channel, make confidently heterozygous. A departure says nothing about the frame. A sample without a linked parent but with
children uses the same statistic to decide whether to bridge its painting-tie breaks; its phase is released relative
to the frame its children give at the first confidently heterozygous bin of each interval between its other breaks
(the exact posterior relative to that frame, so the uncertainty of its homologue order, a convention, is not counted as
phase uncertainty). See [FP18](./phase.md#fp18) and [FP19](./phase.md#fp19).

## Recurrent wrong-allele reads

The site release fits a [painting-informed wrong-read rate](phase.md#site-specific-wrong-allele-reads)
on each contig before computing carrier support and release posteriors. Each cell's likelihood ratio is
marginal over the painting's label posterior (its painted dosage masses), not read from the painting's release.

## Local phase abstention

A child can copy a parental homologue through a tract where both family solves
choose the wrong diplotype for the parent. Family phase propagates noncopy
support from observed ancestors and uses the pre-refit painting's label posterior
(the allele order of its posterior majority at each heterozygote) to check the local
allele order. Within an existing phase set and an
untied painting frame, it withholds phase in high-support bins whose allele
order disagrees with the painting relative to both flanks. Genotypes and
phase-set joins are preserved. See [FP20](./phase.md#fp20).

## Observation law (4.34)

Family phase reads the contig's likelihoods through the [allele-loss channel](observation.md#ob02) at the run's site
rates ([refit fr09](refit.md#fr09)): its own evidence, the transmission passages and the release kernels score $L_m$,
with the redraw $B_m$ from the painting's latent cohort law, and the read-class factors split the miss branch before
the misread. Where the site-error fit rewrites a systematic site's likelihoods from its counts, the rewritten values
pass the channel again, and the fit itself scores both hypotheses (the clean reads and the rewritten homozygote) under
the same loss law at rated sites: a rewritten hom-REF also changes a lost heterozygote's likelihood. At a hard site a missed heterozygote's REF-only reads do not carry a confidently released
hom-REF call against a heterozygous model; at $m=0$ nothing changes.

## Read-class evidence

Family phase scores the fine painting's candidate pairs using the corrected observations
and the confidence divisor. It shares the [read weighting](painting.md#read-state-tempering)
of both painting grids. For fitted carry distance \(c\) in bp the survival weight is
\(\exp(-500/c)\), with zero as the no-carry limit. At finite carry the heterozygote adjustment
retains some of the fitted count law. Overridden cells, corrected rows, bypassed rows and
missing observations receive no adjustment.

The phase builder can reuse the depth ranges selected during fine painting when the
evidence identity, samples and endpoints match. It computes the depth transitions
with the same bounded tables as painting. Missing ranges use the full support selection.
All likelihoods and class messages still follow the current observation law. The
[conditions on reuse](painting.md#conditional-read-history) are the same as for repaint.

For each candidate pair, start from the component's own read-class distribution. With
foreign reads, give the foreign class entry probability \(1-\exp(-m)\), where \(m\) is
twice the declared share times the covering depth per homologue. A corrected row has
zero foreign depth because its likelihoods already account for contamination. With zero
foreign depth the foreign class is unreachable. A library with no measured carry can
still have nonzero foreign depth at an individual site.

During the forward sweep, apply the bin's read transition and observation factors to the
incoming distribution for each pair. Add the confidence-weighted log predictive increment
to the scalar emission, then normalize the outgoing distribution for the next bin. Swapping
the two homologues permutes their read classes and preserves donor identity. A single read
class or an everywhere-deep span uses the scalar score alone.

This calculation assumes a constant recipient pair for its history. When labels change,
the new pair uses its own hypothetical prefix. The [painting filter](painting.md#conditional-read-history)
instead transports histories across potential label changes. Phase evaluates the fixed-pair
scores once for both convention solves, junction scoring, uncertainty and release.
For a fixed read-class width, \(L\) markers and \(K\) founder classes, the per-sample
work is \(O(LK^2)\) without donor tracking and \(O(LK^3)\) with a donor distribution
per recipient pair. See [FP01](phase.md#fp01).

## Post-solve switch-zone refinement and pedigree uncertainty propagation

After both convention solves converge, the release refines bin-level posteriors purely downstream without feeding back
into the block solver:

1. **Per-component interior departure calibration.** Painting's saved contig reference calibration tape is filtered to
   this component's interior bins (`interior_bin_mask` via `padded_switch_zone`), excluding around every unordered MAP
   pair switch edge in either solve a chromosome-mirror-symmetric flank starting at `INTERIOR_SWITCH_DISTANCE` (`2`)
   bins on each side and expanding outward from the edge midpoint until both `INTERIOR_MARGIN_MORGANS` (`0.002` M =
   `0.20` cM) and `INTERIOR_MARGIN_MIN_SITES` (`50` sites) are covered, capped at `INTERIOR_MARGIN_MAX_SITES` (`512`
   sites) per flank on $\Delta M = 0$ coldspots. Every surviving interior cell enters the fit: the cells are streamed
   in place and none is skipped. Maximising the 1-D concave common-rate
   likelihood at painting's saved allele-misread rate yields an interior departure rate \(\varepsilon_{\mathrm{int}}\),
   and the site release uses \(\varepsilon_{\mathrm{rel}} = \min(\varepsilon_{\mathrm{saved}}, \varepsilon_{\mathrm{int}})\).
   This removes within-window crossover inflation from \(\varepsilon_{\mathrm{saved}}\) on sparse panels while
   retaining genuine interior artefact rates on realistic sequencing data.
2. **Topological parent-uncertainty propagation.** Release executes in generation waves \(W_0, W_1, \dots\) ordered by
   pedigree depth, with all samples inside each wave independent and run in parallel. Each linked child contracts its
   exact bin-level meiosis posterior against its parents' gauge-aligned homologue label marginals in exact \(O(BS^2)\)
   per sample rather than conditioning on fixed parental MAP labels. Transient per-sample posteriors are freed on
   return; only samples with pending descendants retain compact \(O(BS)\) bin marginals and sparse switch-zone site
   marginals.
3. **Exact cap-free site-level switch-zone HMM.** Around every MAP switch edge or adjacent-bin posterior total-variation
   jump exceeding `SWITCH_ZONE_TV_THRESHOLD`, `padded_switch_zone` pads each side symmetrically outward from the edge
   midpoint starting at `SWITCH_ZONE_PAD_BINS` (`1`) bin until both `SWITCH_ZONE_PAD_MORGANS` (`0.0005` M = `0.05` cM)
   and `SWITCH_ZONE_PAD_MIN_SITES` (`25` sites) are met, capped at `SWITCH_ZONE_PAD_MAX_SITES` (`256` sites) per flank
   on $\Delta M = 0$ coldspots. Exact site genetic coordinates come directly from `PhaseMap.site_cum_morgans` (evaluated
   on each site's physical position via the component genetic map, falling back to `component_site_morgans` only when
   absent), preserving sharp recombination hotspots and exact span lengths. Inside each zone, a checkpointed
   (`_CHECKPOINT_STRIDE = 512`) exact cap-free site-level forward-backward pass propagates all $n_0 \times n_1$ ordered
   slot pairs in $O(W n_0 n_1)$ time using the diagonal-plus-rank-2 structure of both free-slot and linked-slot
   transition matrices (with automatic full-zone log-domain fallback on underflow or zero-mass states), localising
   within-bin breakpoints and emitting conditional leave-one-site-out posteriors without active-state truncation or
   residual-mass rescaling:
   - *Free slots (`kind == 0`, both unlinked zones and the unlinked slot of a half-linked zone)* advance left/right
     boundary messages (forward on the left, exact adjoint backward on the right; `ldest[:, None] + ldest[None, :]` when
     an unlinked zone starts at bin `0`) and every interior site edge using the copying model's destination log-law
     `ldest` ($\pi$): stay $(1 - r_{\mathrm{edge}}) + r_{\mathrm{edge}} \pi_t$ and move $r_{\mathrm{edge}} \pi_t$,
     matching `slot_log_transition` identically.
   - *Linked slots (`kind == 1`)* advance both left/right boundary messages (`slot_init` when the zone starts at bin
     `0`) and every interior site edge using the exact non-copy failure transition law matching `slot_log_transition`:
     with `failure_rate` ($\lambda$), `failure_length` ($\mu = 1 / \mathrm{failure\_length}$), stationary share
     $p = \lambda / (\lambda + \mu)$, edge scale
     $z = \max(1 - \exp(-(\lambda + \mu) d_{\mathrm{edge}}), \mathrm{NOT\_COPY\_TRANSITION\_MINIMUM})$, entry
     $\alpha = p z$, exit $\beta = (1 - p) z$, and destination log-law `ldest` ($\pi$), copy-to-copy scores
     $(1 - \alpha)(1 - r_{\mathrm{edge}})$ (stay) or $(1 - \alpha) r_{\mathrm{edge}}$ (meiosis switch),
     copy-to-non-copy enters label $t - 2$ with $\alpha \pi_{t-2}$, non-copy-to-non-copy scores
     $(1 - \beta)(1 - r_{\mathrm{edge}}(1 - \pi_{t-2}))$ (stay) or $(1 - \beta) r_{\mathrm{edge}} \pi_{t-2}$ (move),
     and non-copy-to-copy exits to either parental homologue with $\beta / 2$.
   - *Parent-uncertainty contraction:* on linked samples, dense site-zone posteriors contract directly against parental
     homologue marginals in $O(W S^2)$ via `contract_site_zone_meiosis`.
   For parents with children (`G = 2`), left and right boundary messages couple through the exact \(2 \times 2\)
   log-space gauge transition product across the zone and mix sectors by their leave-one-site-out partition weights.
   Site emissions temper by the larger local design effect \(\max(\mathrm{DE}_{\mathrm{bin}}, \mathrm{DE}_{\mathrm{read}})\)
   computed from the fitted exponential read-sharing carry length, falling back to \(\mathrm{DE}_{\mathrm{bin}}\) when
   read sharing is unmeasured. Linked children inherit parental site-level marginals across parental switch zones and
   compose them with their own meiosis switch zones; gauge and children-framed samples project site-level posteriors
   bin-locally onto each bin's anchored orientation (falling back only for pairs absent from that bin to immediate
   within-segment neighbours without crossing phase-set breaks, unbridged tie cuts, or unanchored partitions).
   Every reduction is strictly equivariant under REF/ALT allele exchange and invariant to worker thread count.

   **Limit of the exclusion.** The zone pass leaves out the sample's focal observation conditional on its inputs.
   A linked child's reads can still influence the parental label weights through that child's fitted transmission
   path. The child then uses those weights in both the zone emission and the conversion from copying states to
   label pairs. The exact forward-backward calculation for this conditional chain therefore approximates the
   joint family posterior. Dividing out the child's factor at one bin would still leave evidence from neighbouring
   bins and uncertainty about which homologue was copied.

## Per-founder read-yield channel (FR10)

When `FounderRefit` carries sparse per-founder relative read yields (`yield_sites`, `yield_rho`; [refit fr10](refit.md#fr10)) and both raw counts and the deployed read model are available, family phase builds a compact per-component `PhaseYieldContext` in strictly $O(N A_m)$ memory (gathering counts only on the sparse active release sites $A_m \ll m$ without materialising full-contig counts). Active sites adjusted by `site_error` or already carrying `site_miss` allele-loss rates or site-class overrides are excluded so site-level observation models are never mixed, and QC-A `corrected_rows` retain their contamination-corrected likelihoods. On the remaining active sites, `allele_evidence` recomputes carrier evidence under the ordered read-yield law (`science/shared/yield_loss.py`), `own_terms` removes each sample's exact ordered-yield own contribution across release windows, and `release` patches site posteriors on both main windows and post-solve switch-zone slices while leaving inactive sites and the phase-set witness statistic (`_piece_orientation`) untouched.


