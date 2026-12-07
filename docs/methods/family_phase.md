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
