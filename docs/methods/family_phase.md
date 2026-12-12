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

Family phase uses painting's foreign-read share and its bin matrices
at confidence strength. The read factors use the selected sites, QC-corrected
genotype likelihoods under the [shared observation model](observation.md) and original observation flags. The component entry
uses the own law just before the first bin, or at site zero if the bin starts
there. The entry gives the foreign class the probability \(1-e^{-m}\), where \(m\) is twice the share times
the covering depth per homologue,
and zero for the libraries QC A corrected: their corrected likelihoods already
model their foreign reads ([painting](painting.md#foreign-read-class)).
Each site's P6 exclusion uses the two actual diplotype labels. Reversing the
diplotype swaps the own homologue groups and leaves the foreign class in place.
One-class, deep and unshared rows keep their scalar scores exactly.

For each candidate pair, start the normalized incoming law \(a_{1,p}\) at the
component entry. At bin \(b\), apply the confidence-strength action to obtain
\(v = a_{b,p} M_{b,p}\). The emission is the scalar log likelihood plus the
bin log scale, the operator's output log gauge, and \(\log(\sum_j v_j)\).
The bin log scale includes painting's D5P correction from the same fixed-pair
carry. Where D5P applies, the read increment equals the confidence weight
times the untempered log predictive mass under the incoming law.
Carry \(a_{b+1,p} = v / \sum_j v_j\) to the next bin. The two homologue orders
get the same score since both the incoming law and the action are permuted
together. This scores each observation once along a constant pair. At a
label change the new pair uses its own hypothetical prefix. Both convention
solves, junction scoring, uncertainty and release use these emissions.
See [FP01](./phase.md#fp01) and the [painting read-state model](./painting.md#pr09).

The forward predictor applies the same formula at every share, on the painting's compiled bin matrices. With
\(L\) sites per bin, at most \(K+1\) labels and a fixed class width, the work is \(O(LK^2)\) including the bin
products.

## Post-solve switch-zone refinement and pedigree uncertainty propagation

After both convention solves converge, the release refines bin-level posteriors purely downstream without feeding back
into the block solver:

1. **Per-component interior departure calibration.** Painting's saved contig reference calibration tape is filtered to
   this component's interior bins (`interior_bin_mask` via `padded_switch_zone`), excluding around every unordered MAP
   pair switch edge in either solve a chromosome-mirror-symmetric flank starting at `INTERIOR_SWITCH_DISTANCE` (`2`)
   bins on each side and expanding outward from the edge midpoint until both `INTERIOR_MARGIN_MORGANS` (`0.002` M =
   `0.20` cM) and `INTERIOR_MARGIN_MIN_SITES` (`50` sites) are covered, capped at `INTERIOR_MARGIN_MAX_SITES` (`512`
   sites) per flank on $\Delta M = 0$ coldspots. Surviving interior cells are deterministically strided per sample with
   sample-staggered phase to at most `CAL_REF_MAX_CELLS` cells. Maximising the 1-D concave common-rate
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
3. **Sparse site-level switch-zone HMM.** Around every MAP switch edge or adjacent-bin posterior total-variation jump
   exceeding `SWITCH_ZONE_TV_THRESHOLD`, `padded_switch_zone` pads each side symmetrically outward from the edge
   midpoint starting at `SWITCH_ZONE_PAD_BINS` (`1`) bin until both `SWITCH_ZONE_PAD_MORGANS` (`0.0005` M = `0.05` cM)
   and `SWITCH_ZONE_PAD_MIN_SITES` (`25` sites) are met, capped at `SWITCH_ZONE_PAD_MAX_SITES` (`256` sites) per flank
   on $\Delta M = 0$ coldspots. Active state pairs over each padded zone (`_select_active_pairs`) collect all pairs
   reaching `SWITCH_ZONE_ACTIVE_MASS` (`1e-4`) plus all MAP pairs in the window (for unlinked samples, mirror pairs
   `(u, v)` and `(v, u)` are ranked by their maximum mass, admitted, and dropped together so truncation never splits a
   mirror pair). Ranking prioritises MAP pairs ahead of non-MAP pairs and descending posterior mass; when the candidate
   set exceeds `SWITCH_ZONE_MAX_STATES` (`16`), truncation preserves tie bands by dropping every state in the split
   stratum whose score is at or below `cut_score * (1 + _ACTIVE_PAIR_TIE_REL)` (relative tolerance `1e-6`, where
   `cut_score` is the first excluded candidate's score; MAP states stay protected whenever the cutoff falls in the
   non-MAP stratum), keeping truncation strictly REF/ALT-swap and founder-permutation invariant. Inside each zone, a
   sparse site-level forward-backward pass localises within-bin breakpoints and emits strictly leave-one-site-out
   posteriors (avoiding double-counting site genotype likelihoods at release):
   - *Unlinked zones* (`_boundary_step_log`, `_site_zone_fb_em`) apply uniform off-diagonal reset transitions
     `r_edge / (S - 1)` (stay `1 - r_edge`) on each slot.
   - *Linked and half-linked zones* (`_linked_slot_log_trans`, `_boundary_step_log_linked`, `_site_zone_fb_em_linked`)
     advance both the left/right boundary messages (forward at the left boundary, backward at the right boundary;
     `slot_init` when the zone starts at bin `0`) and every interior site edge using the exact non-copy failure
     transition law on every linked slot (`kind == 1`), matching `slot_log_transition`: with `failure_rate` ($\lambda$),
     `failure_length` ($\mu = 1 / \mathrm{failure\_length}$), stationary share $p = \lambda / (\lambda + \mu)$,
     edge scale $z = \max(1 - \exp(-(\lambda + \mu) d_{\mathrm{edge}}), \mathrm{NOT\_COPY\_TRANSITION\_MINIMUM})$,
     entry $\alpha = p z$, exit $\beta = (1 - p) z$, and destination log-law `ldest` ($\pi$), copy-to-copy scores
     $(1 - \alpha)(1 - r_{\mathrm{edge}})$ (stay) or $(1 - \alpha) r_{\mathrm{edge}}$ (meiosis switch),
     copy-to-non-copy enters label $t - 2$ with $\alpha \pi_{t-2}$, non-copy-to-non-copy scores
     $(1 - \beta)(1 - r_{\mathrm{edge}}(1 - \pi_{t-2}))$ (stay) or $(1 - \beta) r_{\mathrm{edge}} \pi_{t-2}$ (move),
     and non-copy-to-copy exits to either parental homologue with $\beta / 2$; the free slot of a half-linked sample
     (`kind == 0`) uses uniform off-diagonal transitions `r_edge / (S - 1)` (stay `1 - r_edge`).
   - *Residual mass conservation (Law of Total Probability):* across both unlinked and linked/half-linked zones, for
     every zone bin `b` the bin-level posterior mass omitted by active-set truncation (`omitted_b`, zeroing active pairs
     out of `gposts[b]` or `post_bin[b]`, with sum `om_sum`) is preserved verbatim: the site-level posterior is scaled
     by `max(0, 1 - om_sum)` and `omitted_b` is added back (`post_loso * max(0, 1 - om_sum) + omitted_b`, contracted
     against parental homologue marginals on linked samples via `contract_site_zone_bin_const` plus
     `contract_site_zone_meiosis`), so active-set truncation never inflates site posterior calls.
   For parents with children (`G = 2`), left and right boundary messages couple through the exact \(2 \times 2\)
   log-space gauge transition product across the zone and mix sectors by their leave-one-site-out partition weights.
   Site emissions temper by the capped local design effect \(\min(\mathrm{DE}_{\mathrm{bin}}, \mathrm{DE}_{\mathrm{read}})\)
   computed from the fitted exponential read-sharing carry length, falling back to \(\mathrm{DE}_{\mathrm{bin}}\) when
   read sharing is unmeasured. Linked children inherit parental site-level marginals across parental switch zones and
   compose them with their own meiosis switch zones; gauge and children-framed samples project site-level posteriors
   bin-locally onto each bin's anchored orientation (falling back only for pairs absent from that bin to immediate
   within-segment neighbours without crossing phase-set breaks, unbridged tie cuts, or unanchored partitions).
   Every reduction is strictly equivariant under REF/ALT allele exchange and invariant to worker thread count.

## Per-founder read-yield channel (FR10)

When `FounderRefit` carries sparse per-founder relative read yields (`yield_sites`, `yield_rho`; [refit fr10](refit.md#fr10)) and both raw counts and the deployed read model are available, family phase builds a compact per-component `PhaseYieldContext` in strictly $O(N A_m)$ memory (gathering counts only on the sparse active release sites $A_m \ll m$ without materialising full-contig counts). Active sites adjusted by `site_error` or already carrying `site_miss` allele-loss rates or site-class overrides are excluded so site-level observation models are never mixed, and QC-A `corrected_rows` retain their contamination-corrected likelihoods. On the remaining active sites, `allele_evidence` recomputes carrier evidence under the ordered read-yield law (`science/shared/yield_loss.py`), `own_terms` removes each sample's exact ordered-yield own contribution across release windows, and `release` patches site posteriors on both main windows and post-solve switch-zone slices while leaving inactive sites and the phase-set witness statistic (`_piece_orientation`) untouched.


