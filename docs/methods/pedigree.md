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
The report converts U into nominal units using `unit_morgans` and `tail_morgans`.
The transmission decision uses the callable distance for each proposed relationship.
A panel-wide length cannot say which transmissions were observable. The original
forests still use their fitted contig and bin features. A chromosome count alone
does not enable any additional transmission decision.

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

### Transmission evidence on a genetic map

The score for a pair asks whether both copies of the child could have come
from those parents. The score for one name asks whether a donor is identifiable
when the other parent may be missing. An additional check can withdraw a pair
if other proposals in the same panel show much less conflict.

Use this evidence only with an exhaustive donor search. For up to 129 samples
there are at most 128 potential donors per child. The bounded search on larger
panels does not provide the same comparison with all alternatives. In that case
or on a map with no measurable span, keep the underlying fitted graph.

**Exposure.** Reconstruct each interval on the same Haldane working map as the
material summary. A numerical floor used by the selector contributes zero.
The map may include fallback distances from a configured or estimated rate.
Count an interval only within one component, with diploid calls and local SNP
support at both ends for the comparison. Sum those distances in Morgans.
A trio and a one-donor proposal for the same child can have different sums.

The fit models informative distance as this callable span times the graded
support fraction across bins. For a trio take the smallest of the two dyad
fractions and the joint fraction. This approximation assumes support is
distributed like the callable map. It can be less accurate where marker
density or missing data vary systematically with map position. Splitting a
component loses the boundary interval. It cannot create genetic distance.

**Rival identities.** A smoothed score can favour the more complete of two
otherwise indistinguishable proposals. For each rival, count evidence that
supports the proposed transmission and contradicts the rival at the same
bin. With affirmative mass $s$ and rival conflict mass $d$, the overlap is
at least $\max(0,s+d-1)$. Sum this lower bound and require it to exceed
the proposal's entire conflict mass, including sites the rival lacks. This
is deliberately conservative. A missing observation supplies no evidence
against either candidate. A competitor with no common evidence can therefore
prevent an addition.

**Skipping a generation.** A sampled grandparent can look like a parent when
the intervening parent is absent. A crossover in the grandparent's gamete
can pass through the missing parent. Seeing that crossover in the child
does not establish the number of generations.

Consider a putative parent in a trio. As a screen, ask how easily one
unobserved intermediate could pass DNA of that grandparent's origin at
all supported bins. At the first supported bin on a chromosome, the
probability is $1/2$. Between adjacent supported bins at distance $d$
Morgans, the Haldane switch probability is $r=(1-\exp(-2d))/2$. Multiply
the chance of keeping that origin by $q=1-r$. This includes even numbers
of crossovers between endpoints. Start again on another chromosome.
A component break, plateau or missing endpoint contributes no transition
information. Splitting a chromosome into components cannot add independent
segregations.

For an open count, two unobserved siblings might both pass on material
from the same grandparent. The contributing sibling can change along the
chromosome. Under independent meioses, the initial probabilities that one
or both transmissions carry that origin are $1/2$ and $1/4$. Propagate
those two masses with the transition matrix below, in that order, dropping
paths with neither contribution at a supported bin.

$$
\begin{pmatrix}
q^2+r^2 & rq \\
2rq & q^2
\end{pmatrix}
$$

In both cases use the negative log of the surviving mass. For each of
$N-1$ possible grandparent identities, require at least
$\log((N-1)/\epsilon)$ units of evidence in natural logs, where
$\epsilon$ is the statement error budget. In a trio either proposed donor
could be the substituted grandparent. We count identities because a single
grandparent can occur in many candidate pairs. The screen precedes the
graph decisions below.

The probability calculation describes fixed observation points under a
simple inheritance model. Here, a bin enters the calculation when the
candidate has positive transmission support there, so the endpoints
themselves depend on the data. Partial allele matches, shared ancestry,
map error and other routes through unsampled relatives can mimic this
signal. Only whole-pedigree simulation can assess the error rate of the
resulting decisions under the simulated sampling law.

**Order of decisions.** The coefficients and selection boundaries in
[parameters.py](../../haplotype_reconstruction/science/pedigree/budget/parameters.py)
come from simulated pedigrees. The three scores use separate logistic fits.
The fit centers each predictor and divides by its standard deviation.
It adds half the sum of squared slopes to the negative log likelihood,
leaving the intercept unpenalized. Terms with a specified direction
use nonnegative slopes after orienting the predictor. The stored
coefficients include the change back to the original predictor scales.
Their values rank evidence. They do not estimate the probability that a
particular fish has the named parents.

1. Before reconsidering dependent assertions, score each proposed pair
   relative to the other pairs with callable span. The fit includes donor
   conflict, separation, changes of the transmitted copy, repeated support,
   panel error and the lead over the runner-up. Relative contrasts use
   the square root of the raw callable span. The individual terms use
   informative distance. Compute all contrasts before making withdrawals.
   At equal cost for losing a correct pair and retaining an incorrect one,
   withdraw at nonpositive fitted log odds. Reconsider affected counts and
   marginal names before scoring any sets of second parents.
2. After orientation and set decisions, rank trios by inheritance conflict,
   the lead over the runner-up, reverse compatibility, donor separation,
   graded support and genetic distance. A qualifying pair must be
   distinguishable on common observations. Both reverse comparisons must
   be observed and the two donors must distinguish their copies.
3. Add a pair only when both donors have supported counts. Counts of zero,
   one and two all qualify. A parent with sequenced parents of its own can
   therefore support children in later generations.
4. For a child without a qualifying trio, consider one name with the other
   parent's sampling status left open. The donor must have a strong trio
   of its own and be uniquely favoured over the alternatives. The
   one-donor score uses conflict, exposed inheritance, directional changes,
   alternative donors, distance and family support. Require evidence for a
   switch of the transmitted donor copy within a component. When a map
   plateau occurs, check the exchange again with tracks split at each
   zero-distance interval. Independent
   assortment alone can make a grandparent look like a parent if two
   unsampled siblings both transmit that grandparent's material.
5. Exclude previous cycle withdrawals, ambiguous orientations and members of
   second-parent sets from new assignments. In the joint graph include all
   proposed and existing edges, every possible second parent and both
   orientations of ambiguous dyads. If an added edge lies in a strongly
   connected component with its endpoints mutually reachable, reject its
   entire proposed statement. Remove marginal proposals that lose their donor's
   trio in the same pass.
6. A pair can give its child an exact parent count during this pass. For
   strong trios still waiting on those counts, propagate support from the
   established counts until no further trio has both donors resolved.
   A higher fitted boundary applies to these dependent additions because
   an error in a newly established count could propagate down the graph.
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

[Mapped transmission](../../haplotype_reconstruction/science/pedigree/budget/mapped.py)
uses one temporary vector of B entries per worker. A strong proposal can
require testing every rival on B bins, with early termination once a lead
is established. The extra work is bounded by $O(N B P^2)$ for the fixed
scan cap $P=128$ and is skipped above that cap. It uses constant-time
lookups on the existing founder tables. See also
[withdrawal](../../haplotype_reconstruction/science/pedigree/budget/graph_release.py)
and [graph propagation](../../haplotype_reconstruction/science/pedigree/budget/lineage.py).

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

### Mapped transmission qualification

In simulated crosses the full pedigree generates transmissions before any
parents are hidden. A missing parent's parent stays a grandparent in the
truth. Three quarters of the draws use crosses enriched for differentiated
founders and overlapping generations. The rest cover broader structures,
including related founders, backcrosses and missing generations. A quarter
of draws vary chromosome count from 2 to 32, mean genetic length from
0.035 to 3.5 Morgans and marker density. Some panels have unequal lengths
and some components are split. Sample order is randomized.

Fitting used 73,728 simulated pedigrees. We compared ranking variants and
selected the first pair and open-count boundaries on a different 49,152
pedigrees. We maximized retained proposals at the most conservative
development target tested, an empirical error rate of 0.02% among pedigrees
receiving those proposals. The retention fit also used 24,576 additional
simulations with severe observation error or blocks of missing calls. A
criterion based only on the proposed pair had removed too many correct
pairs in that experiment.

A further development sample of 393,216 pedigrees exposed errors in pairs
supported by counts established in the same pass. We used the interval
between adjacent scores that retained the most such pairs subject to an
upper error estimate of 0.1%. The screening calculation used a one-sided
99% binomial upper limit to allow for five groups. These samples influenced
the decision and provide no independent accuracy estimate.

In a second development sample of 393,216 pedigrees, two of the 4,983
pedigrees receiving dependent additions had a wrong pair. The one-sided
95% upper bound was 0.126%, above the budget. In both cases a grandparent
substituted for a missing parent. Both proposed donors showed crossover
evidence. Removing the strongest chromosome's contribution prevented
only one error. These observations motivated the grandparent screen.

On 98,304 additional short panels with overlapping generations and two to
eight chromosomes, an early candidate made 64 errors in new statements.
The grandparent screen reduced this to one error among 7,781 additions.
It also withheld many correct calls. A replay on saved TroMau paintings
recovered 63 of the 72 manually reviewed directions. The nine omissions
prompted us to revisit the open-count boundary, which we had selected
before adding the screen. This use of TroMau makes agreement with the
reviewed set a consistency check. We selected the new boundary using
only the first 393,216 simulated development pedigrees, with the same 99%
screen as for dependent pairs. Among eligible nonnegative scores, the
selected boundary retained 412,517 names. Of 56,507 issuing pedigrees,
39 had an error. Selection used simulation truth only. On the short panels
the final graph made 5 errors among 9,427 new statements. Four of
2,715 open-count additions were wrong (0.147%), above the aggregate target
in this short-panel subgroup. These are development results.

**Independent checks.** For each group, count a pedigree once if it issued
at least one statement in that group, and once as a failure if any of those
statements was wrong. The table shows failures divided by issuing pedigrees
and the one-sided 95% Clopper–Pearson upper limit. Calibration and verification
each used 1,179,648 new pedigrees. A further 393,216 independent pedigrees
supplied the same observations to both releases. Group limits are individual.
They do not describe a single pedigree's risk or give simultaneous coverage
for every cross design.

| Group | Calibration | Verification | Paired check |
| --- | ---: | ---: | ---: |
| New pair, prior counts | 5 / 170,360 (0.0062%) | 3 / 170,938 (0.0045%) | 1 / 56,923 (0.0083%) |
| New pair, dependent | 1 / 14,605 (0.0325%) | 3 / 14,478 (0.0535%) | 0 / 4,820 (0.0621%) |
| One name, open count | 131 / 169,625 (0.0893%) | 131 / 169,710 (0.0892%) | 45 / 56,501 (0.1021%) |
| Existing pair, prior counts | 1 / 370,867 (0.0013%) | 3 / 370,962 (0.0021%) | 0 / 123,516 (0.0024%) |
| Existing pair, dependent | 0 / 71,605 (0.0042%) | 1 / 71,352 (0.0066%) | 0 / 23,778 (0.0126%) |

The paired check missed one prespecified limit. For open counts the
observed rate was 0.0796%, but its upper limit was 0.1021%, above 0.1%.
The separate verification rate was 0.0772%. At that rate, 56,501 issuing
pedigrees would give 43.6 failures on average with a standard deviation
of 6.6. We attribute the difference in the bounds to sampling variation
and the smaller size of the paired sample. The paired sample alone does
not establish the target for this group. We kept the samples separate
and did not adjust the model or extend the test after seeing this result.

The reported group allowances round the calibration limits up to the next
0.01 percentage point, using the larger of the first-pass limits for new
and existing pairs. The allowances do not enter the ranking. Over all
reported statements, verification found 1,018 of 25,581,310 (0.0040%) wrong.
Separate simulation designs can have higher error rates. Unobserved
relatives, particularly grandparents, remain a source of mistaken names.
In verification, all 132 wrong open-count names in this group were
grandparents of third-generation offspring with no sampled parents.

For F3 offspring, 136 of 482,013 additional statements were wrong
(0.0282%). Counting each pedigree once, 135 of the 89,471 pedigrees
with F3 additions had at least one wrong F3 addition (0.151%).
This excess recurred in calibration (132 of 89,320) and in the paired
comparison (45 of 29,652). Across generations, all 138 additions for
offspring with neither parent sampled were wrong. In this setting, any
newly named parent is necessarily incorrect.

Risk also varied with the genetic length of the panel. Among pedigrees
receiving additions in verification, 98 of 80,772 had a wrong addition
on maps from 5 to under 20 Morgans (0.121%). On maps of at least
20 Morgans, 38 of 187,872 did (0.020%). These comparisons describe the
simulated mixtures within each group. They do not isolate the effect of
map length.

In the paired comparison, correct named links changed from
10,509,153 to 11,198,578, a change of +6.56% (95% interval +6.50% to +6.62%).
Wrong names changed from 2,319 to 537. Wrong statements fell from
1,230 of 8,017,679 to 352 of 8,528,601. Correct statements
across all assertion types changed from
8,016,449 to 8,528,249, a change of +6.38% (95% interval +6.32% to +6.44%).
Relative differences use the ratio of totals, with uncertainty from the
paired differences at pedigree level. Counts include only sampled
individuals. Every simulation retains the ancestry through unsampled individuals
when scoring the claims. The results describe the specified simulation
mixture. There is no independent truth for the real cross.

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
