# Pedigree scoring and release

The decision compares the founder alleles underlying the painted paths of every sample.
Every other sequenced sample is an eligible parent. A name supplies an identifier and breaks exact ties in
slot order. No cohort or sex label supplies evidence.

The run and scatter commands share one [decision](#pd18). The [material summary](#material-units)
describes the input data. See [PD25](#pd25) for output semantics and
[PD27](#pd27) for the checked graph.

N denotes samples, C contigs, B bins, M selected markers and S source states.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="material-units"></a>
## Material summary

Within each bin the painted class identifies a row of the refitted founder panel.
For each pair of rows, take the selected sites where both rows have a call and the
panel has both alleles. Let $s$ count these sites and $d$ count their differences.
The working evidence model retains each site independently with probability one half.
The chance of retaining a difference is $U=1-2^{-d}$. The chance of retaining at
least one comparison is $Q=1-2^{-s}$. Thus conflict has weight $U$, agreement has
weight $Q-U$, and $1-Q$ is uninformative. Even two references to the same founder
supply no agreement when no usable site is shared.

For example, at eight shared sites, one difference gives 0.50 conflict and about
0.496 agreement. Five differences give about 0.969 conflict and 0.027 agreement.
This working scale describes how much allele evidence separates paths. It gives
neither a sequencing error rate nor a posterior probability of relatedness. Linked
sites can repeat the same biological evidence.

A compound comparison uses one common resolution $z$ between zero and one.
A trajectory conflicts below $U$ and agrees at or above $1-(Q-U)$. The gap
contributes no evidence. Two required matches overlap for the smaller of their
agreement weights. Alternative explanations cover the larger weight. This
convention preserves each comparison's marginal weights without assuming that
similarity is transitive. It makes a specific approximation to joint evidence
when several comparisons use overlapping SNPs.

The same pairwise tables supply unordered genotype overlap, sibling and private
copy evidence, candidate donors, joint transmissions and competing complements.
A putative complementary parent gets credit only where one assignment supports
both transmissions. Both assignments must fail to charge a conflict, and then
only at resolutions where the named anchor has support. A forced transmission
updates just the resolutions on which it is identified. An ambiguous intermediate
bin can therefore preserve a previous assignment elsewhere on the resolution
scale. This is evidence of continuity and does not call a meiotic crossover.

The reference-window painting on refitted founders supplies the ordered components. The stage records
the working map length U over their informative spans. A selector switch probability theta contributes
`-0.5 * log(1 - 2 * min(theta, 0.499999))` Morgans per boundary. Gaps between components contribute zero.
Nominal units follow `unit_morgans` and `tail_morgans` for descriptive reporting. Neither U nor the number
of nominal units is an input to the trained classifier or a release threshold. Information can still change
with the number and extent of observations. Short panels may leave many questions unresolved.

A prepared component needs an observed selected marker whose mixed likelihood
spread exceeds the painting precision floor. Trajectories restart at component
boundaries. The classifier receives component sizes, the number of contributing
contigs, trajectory indices and the corresponding bin-specific support and
conflict weights. An unknown index supplies neither weight.
See [the prepared adapter](../../haplotype_reconstruction/stages/pedigree/prepare.py),
[local founder comparisons](../../haplotype_reconstruction/science/pedigree/junctions.py) and
[the view construction](../../haplotype_reconstruction/science/pedigree/budget_release.py).

<a id="reference-projection"></a>
## Painting the refitted founders for pedigree inference

The [repaint stage](../../haplotype_reconstruction/stages/painting/repaint.py) uses the same
projected read filter as fine painting. It rebuilds founder trajectory classes and reference
windows from the refitted inference alleles and working genetic map. A refit can mask or add
selected markers and split or merge trajectory classes. The refitted panels already
include the accepted label exchanges from fine painting. Their order is fixed for this fit.

The stage first corrects likelihoods for libraries flagged by contamination screening.
Those rows skip both the uniform foreign-read contribution and sparse site overrides.
Other rows use gated conversion or misfit likelihoods where available. For a misfit
site the redraw uses the other samples' fine painting dosage predictions, as in
founder refit and family phase, with the evidence frequencies used at unpainted sites.
This can change the likelihood ratios after normalization. The site-specific allele-loss
channel then applies to all rows.
The reference decode uses the run's calibrated redraw law, error parameters, read sharing
and path and confidence strengths. It fits its own copying and panel-error parameters on
the reference grid. This lets classes and missingness change after refit or read correction.
A window spanning a true crossover can still be summarized by a single pair.

The [compact record](../../haplotype_reconstruction/science/pedigree/reference.py)
`painting/refit_reference` retains the component's selected founder alleles,
marker counts, original window centers and evidence-level trajectory calls.
The classifier can use a named or pooled whole-trajectory class. Background, unanchored,
ambiguous switch intervals, abstentions and purely local allele matches are unknown.
If either track is unknown, the classifier withholds both at that sample and window.
The stricter user-facing release threshold is separate. Genotype probabilities and
top-pair posterior arrays are unnecessary for this record and are omitted.

The reference stage tests selected markers while the corrected observations are still
open. The final robust redraw adds the same term to every genotype likelihood, so its
contribution cancels in the spread. The evidence cohort frequencies suffice for this
check. The record binds the marker limit, stores the supported selection and bin counts,
and carries the full evidence span in Morgans and the allele coding convention. An
empty selection omits that component. Pedigree preparation can therefore use the
record without rereading likelihoods or applying correction a second time.

The pedigree model estimates assertion risks from prepared class trajectories.
It receives neither the read filter's intermediate scores nor a rescaled posterior.
Family phase reads the fine painting, refitted founder panel and released parent edges.

<a id="pd17"></a>
## pd17 Material reach and the material statement

The reach report gives the observed working length, nominal units and the budgeted release statement described
[above](#material-units). The two length cut values are absent. No preflight warning can determine whether a
parent will be released before the prepared data have been assessed.

Implementation: [science/pedigree/budget_release.py](../../haplotype_reconstruction/science/pedigree/budget_release.py).
Cost and scope: O(B) over the prepared layouts.

<a id="pd18"></a>
## pd18 State and exact-configuration release

The seven model files contain eight boosted scores, including separate heads for the
zero and singleton hypotheses. Training starts at the weighted log odds on simulated
pedigrees. Each split stores a feature and two fitted endpoints. Between them the
right-branch weight is $u^2(3-2u)$, where $u$ is the fractional position in the interval.
It is zero below the interval and one above it. The left branch gets the remaining
weight. Missing values go right. Only branches with nonzero weight need evaluation.
Every tree prediction is a convex combination of leaf contributions, so the largest
leaf bounds it.

Candidate intervals come from feature quantiles with extra resolution in the tails.
Training keeps common feature values as endpoints and separates endpoints by at
least about one millionth of a typical feature unit. This avoids fitting a step to
roundoff near zero. The split search uses the fractional path weights in the gradient
and their products in the curvature, including overlap between children. After a tree
grows, all its leaves are fitted jointly. Fitting and prediction use the same intervals,
including for indicators with observations only at the endpoints.

Training, calibration and evaluation use separate simulated pedigrees. Score curves
map evidence to estimated error for each type of statement. They apply to the
simulated inheritance and observation laws. A small error estimate alone cannot
establish accuracy for an individual real cross.

Each sample can receive one statement. An exact pair names both observed parents. A singleton names one and
asserts the other is absent. A zero asserts that neither parent is present. A partial names a parent but
leaves the total count open. A second-parent set names one anchor, confirms that both parents are
present and gives an unordered set of alternatives for the other identity. Withholding makes no claim.

For a second-parent set, success requires three facts together. Two parents are present in the panel,
the anchor is one of them, and the other belongs to the reported set. The joint risk covers this entire
statement. It gives no candidate an individual release probability. When no set can be released, the
ordinary partial may still name one parent with a count range of one to two.

Every eligible donor enters the dyad scan. The pair score uses the supported and
conflicting masses of both assignments of the child's copies. With at most 128
other samples it compares all candidate pairs with usable overlap. In larger
panels the initial screen selects up to 128 donors by oriented and unoriented
evidence. It can then consider up to 256 additional donors whose optimistic
error rates can still improve the ranking. A donor with conflict mass $e$ can
hide at most $r$ of it behind $r$ bins missing in its partner. Paired agreement
cannot exceed either donor's supported mass plus possible partial observations.

Tied bounds receive the same cutoff. When the expansion budget leaves an
unexamined competitor, its optimistic error bounds the runner-up and can
withhold a winner. The scan separately checks every rival for each needed
anchor's best containing pair, residual conflict and callable mass. This
restriction of the pair search can reduce recall. The model uses the resulting
competitors, coverage and dyad summaries to rank parent statements. It checks
competing relatives, excludes directed cycles and requires positive evidence
of absence before reporting zero observed parents.

In a backcross the two parents may themselves have a parent–child relationship.
The pair rank normally penalizes unexplained differences in the parents' estimated
generations. To account for backcrosses, take the excess of the stronger nomination
between them over the weaker reverse nomination. Each nomination loses weight as
its mismatch rises or its lead over the next pair shrinks. Give no credit if the
stronger nomination includes the focal child. Scale the excess by the child's own
pair margin. This reduces the two depth penalties in the ordinary score in
proportion to the support for the link. The separate competing-ancestor penalty,
mismatch costs and final cycle checks still apply. The nomination alone establishes
neither a parent nor a direction.

An exact singleton (`single`, `M1`) excludes every eligible rival complement after setting aside each rival's most
discordant linkage component ([complement exclusion](../../haplotype_reconstruction/science/pedigree/budget/pair_scoring.py),
`pair_scoring.spread`). Because one component is held out per rival, exact `M1` (`single`) release requires at least two
linkage components (`len(ends) >= 2`); on a single component `spread == 0` and singleton exclusion abstains (a partial
naming one parent may still be released). Known released children of the target (`edges[j, 0] == c` or
`edges[j, 1] == c`) are excluded as rival complements, and singleton exclusion abstains (`spread == 0`) when no
eligible rival remains.

Panel error enters the transmission forest and discounts the singleton rank by
$\exp(-25 e)$, where $e$ is the panel error feature. The fitted curve already
incorporates this discount. The subsequent risk adjustment uses the mismatch
rate of the named donor. Rescoring after a withdrawal uses the same rule.

Only incompatible assertions compete. A partial names the same donor as the singleton and is also
consistent with any proposed pair containing that donor. Neither possibility counts against naming
the donor alone. A pair omitting that donor and a zero-parent assertion do compete with the partial.
This rule also applies when recalculating support after a withdrawal and when assessing second-parent sets.
An unresolved direction after cycle removal still blocks reissuing the same assertion as a partial.

For absence, a low estimate from any single score supplies a rank. A seventh calibration curve evaluates
the combined selection on the remaining eligible samples. The final allowance is at least the smallest
individual estimate. The absence check uses the named graph before the final competition adjustment.

The [competition adjustment](../../haplotype_reconstruction/science/pedigree/budget/graph_release.py) can
increase the risk of a pair or an individual parent when the panel supports competing paths. It uses
the frequency of labels private to one sample, unexplained dyads, differences in estimated generational
depth and sharing of unordered genotypes. Evidence of transmission and independent support for the
same pair mitigate the adjustment. The scales describe graded penalties and do not classify the panel
or choose a different estimator.

Losing a child link can expose an excluded rival. Recheck the affected
single-parent and partial-parent assertions together. In each round, score against the same
remaining edges and exclusion weights, then apply all withdrawals together. Each withdrawal
triggers checks of the newly affected parents, even if the kind of assertion changes between
generations. Stop when no further link has to be withdrawn. Recheck affected zero-parent
assertions against the resulting graph. Only those rows need new absence
scores. All samples still enter panel summaries and all eligible rivals still
compete. This adjustment only withholds an assertion and never
substitutes a different name or count.

A calibrated set is considered only for a released individual parent. For every alternative, the panel
compares the child's remaining trajectory against that donor on bins where the anchor explains one copy
and all three trajectories are known. It requires coverage for every alternative. The proposal retains
at least two candidates, all ties at the second rank, and multi-component competitors as compatible as the leader
after discounting their most discordant component when at least half of their coverage remains. A proposal spanning
all alternatives conveys no restriction and is withheld. Confirmed descendants of the child are excluded upfront from
the eligible alternative pool, preventing any cyclic set assignment. These are
per-alternative checks. The method makes no claim that arbitrary choices across different rows form a
jointly consistent graph.

The eighth fitted curve converts the combined evidence into the error allowance for the whole set
statement. It considers coverage, discordance, competing ancestry paths and the extent of support for pairs
and singles elsewhere in the panel. A set that does not meet the error target leaves the one-parent
assertion and its unresolved count unchanged. No individual member inherits the risk of the joint statement.
See [set proposal and release](../../haplotype_reconstruction/science/pedigree/budget/second_set.py).

### Sensitivity to cryptic relatives

Relatives can mimic a missing parent. The complement evidence discounts different estimated
generational depths when unordered genotypes recur. It also discounts private labels,
unexplained paths and a high fraction of singleton assignments. Evidence for other children
of the leading candidates can soften this penalty if the conflict is concentrated in one
component. Children may share relatives and observations.

For a proposed set, the last boosted model estimates support for **one joint statement**.
Both direct parents must have been sampled, the named anchor must be one of them and the
other parent must belong to the reported set. Training treats a missing second parent as an
error even when the anchor is correct and all the alternatives look plausible.

The predictors include log complement evidence, scores for the competing parent statements,
estimated ancestry depths of child and anchor, evidence for other children of the anchor,
panel sharing and the child's compatibility with potential parents. The model can learn that
a small complement score matters differently in different family structures. A zero proposal
score always withholds the set. For positive scores below the smallest normal double, the
log predictor stays at that boundary and a cubic weight brings the rank continuously to zero.

The joint score averages the probabilities from five boosted forests. Each forest
starts at the same log odds and fits 180 trees with a different sequence of sampled
pedigrees. Computing the average probability of success and the average probability
of failure separately preserves precision near the endpoints. The ratio of those
averages gives the odds. This limits the influence of one highly confident fit.

The empirical error curve takes these odds multiplied by the release allowance, putting
odds of 1,000 at unit rank. The reported joint risk is at least the named anchor's estimated
risk. The set decision follows graph withdrawals and cannot add an individual parent edge.
The order of candidates, set membership and the final release decision remain discrete.

For each possible statement the fitted risk curves supply an estimated allowance for error, on the scale
of a fraction. A release must satisfy `RELEASE_ERROR` and the graph and competing-claim checks. The target is
0.001 per issued statement. This is an empirical estimate under the fitted simulation laws. Rates may differ
in populations with different missingness, family structure or errors. The candidate allowances do not form a
posterior distribution. With no observed bins the method abstains throughout.

### When a parent and child cannot be oriented

A marginal statement names one parent but leaves the other parent’s presence
open. A parent and child can share an allele at every informative bin in either
direction. One additional question is whether the same inherited copy can account
for that sharing along each component. The two observed copies at any bin are
unordered. No copy number, input order or generation label establishes a role.

For a proposed child, follow both possible homologues under every least-change
alignment. At resolution $z$, a continuation has a change cost of one if the
two identities conflict at either endpoint. Compare adjacent observations with
all four copies present, bridging intervening missing bins. Carry the mismatch
counts forward according to the cheaper of the direct and crossed alignments.
At an equal cost, both assignments inherit the better preceding history. Charge
a mismatch only when one copy conflicts with both donor copies while the other
has affirmative support. Keep the smaller count at each component end and
restart at the next component. Gaps or shared stretches can conceal switches.

Repeat with roles exchanged at the same resolution. The reverse must have
strictly fewer mismatching bins and strictly fewer affected components.
Integrate this decision over the resolution intervals where it is constant.
Challenge the direction only if the qualifying intervals together span more
than half the unit interval. This is a conservative withdrawal rule. The
fraction of qualifying resolutions supplies no posterior confidence level.

Apply the check to a standalone marginal claim, without a joint set, when the
other person is unresolved, has a standalone marginal claim or has a zero-parent
claim. A positive exact assignment or joint set supplies additional evidence
about the sampled count. A zero-parent decision may depend on having excluded
a candidate as a child. Withdraw this dependent zero when the direction is lost.

This publication step runs after the fitted graph and set scores are complete.
It can weaken a statement and cannot add or reverse a directed edge. All
comparisons use the same fitted graph. The relationship is reported separately
without an orientation, sampled-parent count or independently calibrated subgroup
risk. Only the remaining directed edges can condition phase or recombination.
The scan costs O(B R) time and constant scratch per tested pair. R counts distinct
resolution intervals. The retention scale and floating-point precision bound R
independently of chromosome length.

### Transmission evidence on long panels

The fitted scores can withhold a joint inheritance pattern even when the next best
pair fits much worse. The estimated risk of naming a single donor is especially
sensitive to population-wide sharing. Conversely, when an entire generation is
unobserved, the best available pair can contain grandparents who conflict with
the child over substantial stretches of the genome. Comparing only the two best
ranks misses this distinction.

Use the following additional evidence only in the calibrated range of at
least 12 contigs and 512 bins with exhaustive pair search. Step 1 acts
before reconsidering dependent claims. Steps 2 through 5 follow the
orientation check.
Here contigs count input chromosomes with usable data. Splitting a chromosome
into more assembly components cannot by itself increase this count. A bin's
contribution depends on how well its observed alleles distinguish the possible
transmissions. The fractions below use that graded evidence.

1. First check whether two other called trios have at most 0.1% mismatch
   each on the scan's gap-weighted scale. A low value provides a check
   on background error in this panel. Without two such observations,
   skip this withdrawal check. For an existing
   pair with at least 1% conflict to one donor, require the
   pair's lead over the runner-up to be at least three times the larger dyad
   conflict rate. Otherwise withdraw the pair and exclude it from further
   proposals. Reconsider dependent singletons, open counts and zero counts
   in the normal withdrawal wave before scoring sets of possible second
   parents. Leave the child of a withdrawn pair unresolved in this pass.
2. A strong trio requires at least half-panel coverage, at most 0.1% mismatch
   for the trio and for each dyad, a two-percentage-point gap to competing pairs
   and at least 2% incompatibility in the reverse comparison. The donors must
   themselves differ, show distinguishable copies and contribute observable
   transmission switches. These mismatch fractions measure inheritance
   compatibility. The error probability of a released statement is calibrated
   separately.
3. A new pair requires a strong trio and established sampled-parent counts
   for both donors. Counts of zero, one and two all qualify. Thus two parents
   with sampled parents of their own can support a child in a later generation.
4. An open-count statement requires at least 20 contigs, a unique compatible
   donor with a strong trio of its own and clear conflict with both of that
   donor's parents. Require evidence for both donor homologues and more
   genotype changes in the child. Withhold when another well-observed
   individual shares the child's diplotype over at least half the evidence
   but contradicts the proposed donor. Require provisional transmissions
   through at least two other donors sharing a sampled parent with the
   proposed donor. These related observations are dependent. Qualification
   measures errors across complete simulated pedigrees.
5. Exclude previous cycle withdrawals, ambiguous orientations and members of
   second-parent sets from new assignments. In the joint graph include all
   proposed and existing edges, every possible second parent and both
   orientations of ambiguous dyads. If an added edge lies in a strongly
   connected component with its endpoints mutually reachable, reject its
   entire proposed statement. Remove marginal proposals that lose their donor's
   trio before counting supporting relatives.
6. A pair can give its child an exact parent count during this pass. For
   strong trios still waiting on those counts, propagate support from the
   established counts until no further trio has both donors resolved.
   A closed loop cannot establish its own support. Check all these proposals
   together for cycles against the earlier graph, then propagate again
   without the rejected proposals. This second propagation prevents a
   vetoed ancestor from supporting a descendant. Keep earlier calls, sets
   and open counts fixed. An existing strong pair can qualify
   for a separate risk allowance when both donor counts have become exact.

Each propagation checks two donors per child per round. Each productive
round resolves at least one more child. The graph and additional
comparisons require at most quadratic time and storage in the number of
samples. No generation, sex or sample-name information enters these decisions.
Sparse or isolated pedigrees may lack the evidence required for an additional
call. In particular, related unsampled parents can transmit the same
grandparent's material through both sides of a pedigree.

The withdrawal is in [graph_release.py](../../haplotype_reconstruction/science/pedigree/budget/graph_release.py)
and the transmission checks are in [lineage.py](../../haplotype_reconstruction/science/pedigree/budget/lineage.py).

### How the error target was checked

The package ships seven model files in schema 4 and eight error curves.
Every model stores its predictor names in evaluation order. The two
observed-parent count scores share one file. The five joint fits produce
a single score.

| Model file | Predictors | Trees per fit | Fits |
| --- | ---: | ---: | ---: |
| `j_pair.npz` | 37 | 320 | 1 |
| `h_models.npz` | 66 | 180 | 2 |
| `transmit.npz` | 24 | 220 | 1 |
| `directional.npz` | 45 | 300 | 1 |
| `sib.npz` | 87 | 220 | 1 |
| `edge.npz` | 74 | 220 | 1 |
| `joint.npz` | 45 | 180 | 5 |

The pair fit used 91,648 simulated panels, including backcrosses. Its
calibration used 364,000 families. The joint training design comprised
4,700,000 families. It included 60,556 additional training examples made
by hiding the other parent on selected pedigrees. We compared three
designs on 1,880,000 development families and 235,000 further families
with structured omissions. The selected design retained the omission
examples and used the compact predictor set. Joint calibration used
9,400,000 separate families.

A monotone
regression maps scores to empirical error estimates. For each occupied half-octave of log
evidence, calibration adds half an error and half a success. Resampling holds each simulated
pedigree together. The curve takes the larger of the point estimate and the 95th percentile
of 250 whole-pedigree resamples. A resample cannot invent an unobserved mistake, so this
calibration alone gives no exact upper confidence limit.

The training simulations generate founder alleles, incomplete observations and
short stretches of label confusion between similar founders. The joint learner
scores proposals on pedigrees disjoint from calibration. The separate calibration
design mixes ordinary inheritance, correlated errors, a hidden parent and a
hidden parent in a later brood in proportions 24, 10, 3 and 10 out of 47. The
last design also omits early ancestors. Validation compares the resulting
statements with the independently simulated direct parents.

Several children in a pedigree can receive second-parent sets. Calibration therefore also
measures how often a pedigree with any released set contains at least one wrong set.
Each pedigree contributes at most one failure at any given rank threshold. Starting at
rank 4 and proceeding toward weaker evidence in half-octaves, we count all proposals
at or above each threshold. A mistake among the highest scores consequently affects
all lower thresholds. The family allowance uses the largest one-sided 95% binomial
upper estimate over the thresholds visited so far. Above rank 4 the family allowance
is constant. Between grid points, interpolation starts on the stronger side of each
boundary. The table retains the larger of this family allowance and the local estimate
for a single statement. The calibration sample has a fixed mix of designs and informed
the method, so the resulting curve is an empirical estimate.

The independent family check uses new pedigrees in seed order from the same mixture,
with each design drawn independently. The stopping rule depends on the number of
pedigrees receiving a set, never on their errors. The test applies to the combined
population of issuing pedigrees. A design with few qualifying families may still
have appreciable uncertainty even if none of its issued sets is wrong.

In the independent 4.55 check, the first 20,000 issuing pedigrees appeared
within 1,659,439 draws. We fixed that sample before checking truth and
included all 26,021 joint statements. Five pedigrees each contained one
wrong statement. The one-sided 95% Clopper–Pearson upper limit on the
family error probability was 0.0526%, below the 0.1% target. All five
errors came from the later-brood omission design, which contributed
16,820 issuing pedigrees. The other three designs contributed 1,482, 651
and 1,047 respectively. Those smaller samples cannot establish a separate
0.1% bound for each design.

### Long-panel qualification

Calibration of the first pass used 638,976 independent simulated pedigrees. Three quarters
came from crosses enriched for differentiated founder populations, including
contemporaneous sampling of two offspring generations. The other quarter
included related founders, missing generations, short maps, backcrosses
and broad variation in parental visibility. The simulator transmitted
both copies through the complete pedigree before masking samples. A
grandparent never replaced a missing parent in the truth. Sample order was
randomized and some contigs were split into multiple components.

Each pedigree contributes once to each class it receives. A single wrong
statement in the class makes that pedigree a failure. For an open count the
parent must be correct, regardless of whether another parent was sampled.
For a pair both parents must be correct. One-sided 95% Clopper–Pearson
upper limits on these conditional error frequencies give empirical group
allowances, rounded upward to one significant digit. They describe the
simulation mixture. They are not individual posterior probabilities.

| Class | Issuing pedigrees | With errors | Upper limit |
| --- | ---: | ---: | ---: |
| Additional pairs | 53,302 | 0 | 0.00562% |
| Existing pairs meeting the same criteria | 196,179 | 0 | 0.00153% |
| Both classes of qualifying pairs | 204,778 | 0 | 0.00146% |
| Additional open-count names | 17,754 | 2 | 0.03546% |

The larger pair allowance replaces the fitted error estimate for existing
pairs meeting these conditions and also applies to newly named
pairs. Both groups use the same evidence criteria. New open-count statements
receive their own group allowance. Individual fitted scores and the scoring
curves for the other statements are unchanged. A complete
pedigree can contain multiple sibships and many related children.
Counting those children as independent trials would overstate precision.

On a separate fixed sample of 638,976 simulated pedigrees, 4.55 made
2,940 erroneous statements out of 14,328,990 and the first pass made
1,999 out of 14,689,999. Correct named links increased from 18,699,967
to 19,272,514 out of 39,103,649 possible directed links to sampled
parents. Wrong named links fell from 5,656 to 3,791. This comparison
includes 118 correct links lost and 572,665 gained.

| Confirmation class | Issuing pedigrees | With errors | Upper limit |
| --- | ---: | ---: | ---: |
| Additional pairs | 53,229 | 0 | 0.00563% |
| Existing qualifying pairs | 195,713 | 0 | 0.00153% |
| Additional open-count names | 17,317 | 1 | 0.02739% |

All 16,381 new pairs where both donors had two called parents were
correct in this sample. The open-count error named a grandparent when
both parents were unsampled. Only 603 pedigrees received added
open-count names in the third offspring generation. The upper limit
for that subgroup was 0.78%. The pooled estimate cannot establish
the error target separately for that generation or for any real cross.
Both unsampled parents in that error were full siblings. They could
each transmit part of the same grandparent's genome. The child could
then share an allele with that grandparent across nearly the entire
panel, even though the shared copy came through different parents.

### Pairs supported by newly established parent counts

For the next step we used a fresh calibration sample of 1,179,648
pedigrees from the same mixture. We separated new pairs from pairs
that already had both names but gained support when the donors' own
counts became clear. We counted failures by issuing pedigree for each
group and rounded the one-sided 95% upper limit up to the next
0.01 percentage point. The allowances affect reported risk only.

| Calibration group | Issuing pedigrees | With errors | Upper limit | Allowance |
| --- | ---: | ---: | ---: | ---: |
| Newly named pairs | 6,752 | 0 | 0.04436% | 0.05% |
| Existing pairs with new support | 31,147 | 0 | 0.00962% | 0.01% |

We fixed both allowances before testing another 1,179,648 simulated
pedigrees. The additional step named 12,256 pairs and reassessed
136,740 existing pairs. Neither group contained a wrong pair. The
one-sided 95% upper limits were 0.04428% across 6,764 pedigrees
receiving new pairs and 0.00959% across 31,239 pedigrees receiving
reassessed pairs. These limits apply separately to the two groups.
Only 538 pedigrees received new pairs in the third offspring generation.
All 800 such pairs were correct, but the upper limit for that subgroup
was 0.55528%. The broader designs supplied only 51 pedigrees with new
pairs, too few for a separate 0.1% bound.

On this confirmation sample we compared the complete 4.57 decision
with 4.55 on the same simulated observations. The input contained
72,184,179 directed links to sampled parents. The statement error rate
counts every incorrect issued assertion, including incorrect parent
counts and second-parent sets.

| Release | Correct links | Wrong links | Issued statements | Wrong statements | Statement error rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4.55 | 34,582,790 | 10,138 | 26,493,477 | 5,310 | 0.02004% |
| 4.57 | 35,668,447 | 7,077 | 27,176,121 | 3,771 | 0.01388% |

The relative gain in correct links was 3.139%. Correct links for
third-generation offspring increased by 22,329 overall. Within the
294,222 pedigrees designed to sample two offspring generations together,
the third generation lost 22 correct links while wrong links fell
from 4,528 to 1,909. These designs include unsampled parents with
sampled full siblings. The direction of the overall change need
not hold in each family structure.

### Directed parent recovery on common simulated observations

A separate diagnostic compared versions 4.54 and 4.55 on 560,000 simulated
pedigrees. A correct edge names a true sampled parent in the right direction.
A set of alternatives contributes no additional directed edge. The same
observation panels were used for both versions.

| Simulation | True edges | Correct in 4.54 | Correct in 4.55 | Extra in 4.54 | Extra in 4.55 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 3,420,532 | 90,650 | 251,840 | 8 | 8 |
| Transfer | 3,475,340 | 164,559 | 454,592 | 1 | 9 |
| Later-brood omission | 22,421,229 | 3,518,080 | 8,283,137 | 117 | 348 |

These comparisons informed the singleton adjustment. The omission design
accounts for most edges, so the pooled gain depends on the simulated mix.
For deliberately masked children, errors across issued statements rose from
25 in 24,228 to 94 in 54,266 (0.173%). This subgroup exceeded the nominal
target. It includes several statement types and differs from the issuing
pedigrees in the independent check of joint sets.

A separate comparison on 682,880 fresh pedigrees isolated the singleton
adjustment. Correct exact singletons increased from 43,017 to 135,865.
Of 92,866 newly issued singletons, 18 were wrong. They occurred in 18 of
43,941 pedigrees with a newly issued singleton. These experiments measure
pedigree decisions on simulated observations. Performance also depends on
the quality of the upstream founder reconstruction and painting.

Implementation: [science/pedigree/budget/scan.py](../../haplotype_reconstruction/science/pedigree/budget/scan.py),
[decision and graph conditioning](../../haplotype_reconstruction/science/pedigree/budget/graph_release.py).

With K founder rows, local evidence takes O(M K²) time and O(B K²) space.
The donor scan takes O(N² B + N P² B) time, where P is at most the smaller
of N and 384 for the default screens. Its working space is O(N B + N²)
plus O(P B) per worker. Packed comparisons, exact fixed-point arithmetic on
representable weights and floating-point comparisons implement the same
model. Component genotype overlap can use up to O(N² B K²) time. A component
with b bins has at most min(b, K²) different unordered genotypes per person.
Second-parent exclusion uses at most three outgoing parent proposals per
sample and a fixed-width priority queue for strongest descendant paths.
Together these checks take O(N² + N B (K+N)) time.

<a id="pd19"></a>
## pd19 Complete view

The complete relationships table contains resolved exact configurations. Rows with no exact configuration
stay unresolved, even if the edge graph contains one supported parent. The same complete calls enter
simulation scoring for exact-configuration credit.

Implementation: [science/pedigree/budget_release.py](../../haplotype_reconstruction/science/pedigree/budget_release.py).
Cost and scope: O(N).

<a id="pd20"></a>
## pd20 Marginal edges

The edge graph includes every named released parent. A marginal assertion gives a lower bound of one and an
upper bound of two. A calibrated second-parent set instead fixes both count bounds at two. It still
releases only the individually supported anchor. The list of alternatives cannot change the phase edge
identity. A fully unresolved row gives bounds zero and two, while each exact answer has equal bounds.
Family phase and recombination condition on the oriented edge list. Counts alone add no conditioning link.

Implementation: [science/pedigree/budget_release.py](../../haplotype_reconstruction/science/pedigree/budget_release.py).
Cost and scope: O(N) after canonical parent slots have been assigned.

<a id="pd24"></a>
## pd24 Released parent order and ParentEdges

Rank released parent pairs by descending observed-site counts in configured-contig order, reading only until all pairs are distinguished, then by sample name. Apply the explicit slot convention; a single parent starts in the first slot. Order edges child-major then slot. Bind both the exact conditioning digest and the product derivation identity. Slots carry no sex or biological parent-order meaning.

Implementation: [science/pedigree/budget_release.py](../../haplotype_reconstruction/science/pedigree/budget_release.py), [science/pedigree/slots.py](../../haplotype_reconstruction/science/pedigree/slots.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N log N). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd25"></a>
## pd25 Report tables and published views

Each input sample receives a row in `pedigree/budget_assessment.csv`. Its selected assertion accompanies the
estimated error for that statement, blank for a withheld row, and the candidate-specific allowances.
`relationships.csv` contains exact answers and `partial_relationships.csv` also contains the individual
edges reaching phase. `second_parent_sets.csv` lists one row per alternative with the common joint risk.
The typed `Pedigree.second_parent_sets` exposes the sample index, anchor, candidate indices and risk for
subsequent analysis, all on the stored sample axis. Each entry in
`Pedigree.undirected_pairs` identifies two samples in canonical order. The
`undirected_pairs.csv` table uses input order and makes no assignment of roles.
The [output dictionary](../user/outputs.md#pedigree-tables-and-json) gives the row
meanings and the handling of unused diagnostic tables.

Implementation: [outputs/reports/pedigree.py](../../haplotype_reconstruction/outputs/reports/pedigree.py)
and [view construction](../../haplotype_reconstruction/science/pedigree/budget_release.py).
Cost and scope: O(N + C + L) report rows, where L counts second-parent memberships.

<a id="pd27"></a>
## pd27 Stage orchestration, records, identities and consistency checks

One gather serves the normal and scattered paths. The reader checks the prepared and observed sample axes
and their dependent paintings, observation records and working maps. The genome decision uses separate
contig readers and then one parallel panel scan. Marker counts and identifiers only assign canonical slots
after all assertions have been fixed. The release is published as one schema-17 product.

The derivation includes Python source dependencies, fitted coefficient and curve contents, the budget,
the tie direction, ordered samples and contigs, the numerical policy, and the preparation and evidence identities.
A matching resume needs no model fit or panel scan. Phase
loads the released graph by the independently reconstructed identity and binds its own identity to the edges.

Implementation: [records](../../haplotype_reconstruction/stages/pedigree/records.py),
[decision](../../haplotype_reconstruction/stages/pedigree/decision.py),
[precheck](../../haplotype_reconstruction/science/pedigree/precheck.py) and
[model data](../../haplotype_reconstruction/stages/pedigree/model_data.py).
Cost and scope: chromosome preparation ([stages/pedigree/prepare.py](../../haplotype_reconstruction/stages/pedigree/prepare.py)) followed by one [PD18](#pd18) scan and report construction.

<!-- named mechanism anchors -->

## Named mechanisms

<a id="child-read-state"></a>

**Child read state:** prepared chromosome component records; see [Material summary](#material-units).

<a id="inputs-and-outputs"></a>

**Inputs and outputs:** see [PD27](#pd27).

<a id="label-posterior"></a>

**Label posterior:** the pedigree reads none. Its inputs are the released classes and the selected markers of the reference decode; see [Material summary](#material-units).

<a id="preparation-markers-and-source-factors"></a>

**Preparation markers and source factors:** see [Material summary](#material-units).

<a id="products-and-published-tables"></a>

**Products and published tables:** see [PD25](#pd25).

<a id="release-rule"></a>

**Release rule:** see [PD18](#pd18).

<a id="released-parent-order-release-22"></a>

**Released parent order:** see [PD24](#pd24).

<a id="transmitted-state-projection"></a>

**Transmitted state projection:** see [Material summary](#material-units).
