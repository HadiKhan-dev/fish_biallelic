# Pedigree scoring and release

The decision sees prepared local founder classes and the corresponding painted paths for every sample.
Every other sequenced sample is an eligible parent. A name supplies an identifier and breaks exact ties in
slot order. No cohort or sex label supplies evidence.

The run and scatter commands share one [decision](#pd18). The [material summary](#material-units)
describes the input data. See [PD25](#pd25) for output semantics and
[PD27](#pd27) for the checked graph.

N denotes samples, C contigs, B bins, M selected markers and S source states.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="material-units"></a>
## Material summary

Bin-local alleles determine which trajectories can share a label. Require the same compatibility
neighbourhood for all members of a class. Different observation masks need at least two agreeing
overlapping markers and no conflicting calls. Identical nonempty masks with identical alleles
still pool. Fully unobserved trajectories remain distinct.

The reference-window painting on refitted founders supplies the ordered components. The stage records
the working map length U over their informative spans. A selector switch probability theta contributes
`-0.5 * log(1 - 2 * min(theta, 0.499999))` Morgans per boundary. Gaps between components contribute zero.
Nominal units follow `unit_morgans` and `tail_morgans` for descriptive reporting. Neither U nor the number
of nominal units is an input to the trained classifier or a release threshold. Information can still change
with the number and extent of observations. Short panels may leave many questions unresolved.

A prepared component needs an observed selected marker whose mixed likelihood spread exceeds the painting precision floor. Each component restarts its trajectories. Within a bin, paths with identical selected-marker alleles are
pooled into a local class, and unknown painted labels stay unknown. The classifier receives these local
classes and the corresponding trajectory labels, the component sizes and the number of contributing contigs.
It can exploit path continuity without treating a pair of identical within-bin haplotypes as distinguishable
ancestors. See [the prepared adapter](../../haplotype_reconstruction/stages/pedigree/prepare.py),
[local class pooling](../../haplotype_reconstruction/science/pedigree/junctions.py) and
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

The six packaged tree models retain their trained features, thresholds, leaf values and calibration
tables. Scores use a continuous extension. Each split passes mass down its two branches with a
cubic smoothstep. Its normal half-width is one quarter of the nearest distinct threshold gap for
that feature, limited by distance to zero and one. An isolated split uses a relative scale of 0.001.
At exactly zero or one, keep the trained left branch at equality and finish the transition within
one unit of float32 precision at one. This preserves discrete indicators while leaving the score
continuous. Missing values take the trained right branch. Evaluate only branches with nonzero
weight. The tree score is a weighted sum of leaves, bounded by the largest leaf.

Smoothing can change candidate order and release support. The packaged calibration reflects its
training distribution. Simulated edge or configuration counts alone cannot validate very small
reported risks, and the model supplies no ground truth about a real cross.

Each sample can receive one statement. An exact pair names both observed parents. A singleton names one and
asserts the other is absent. A zero asserts that neither parent is present. A partial names a parent but
leaves the total count open. A second-parent set names one anchor, confirms that both parents are
present and gives an unordered set of alternatives for the other identity. Withholding makes no claim.

For a second-parent set, success requires three facts together. Two parents are present in the panel,
the anchor is one of them, and the other belongs to the reported set. The joint risk covers this entire
statement. It gives no candidate an individual release probability. When no set can be released, the
ordinary partial may still name one parent with a count range of one to two.

Every eligible donor enters the dyad scan. Pair scoring uses bit sets over the jointly observed bins.
Above 128 overlapping donors, the oriented screen takes up to 64. If its cutoff splits a tie, the entire
group goes to the second screen, which fills the remaining places by unoriented rate. If the final cutoff
would split a group, omit that whole group. A pair involving an omitted tied donor cannot explain more
than that donor's compatible bins. Withhold the proposed pair if its smoothed error fails to beat the
optimistic bound 0.5 / (1 + compatible bins). A singleton receives credit for belonging to a best
pair only if its best containing pair also scores at or below this bound. This can reduce recall.
The resulting panel is approximate,
and the reported gap is against other scored pairs. The model retains
their best residuals, closest competition and evidence by donor. Dyad summaries track missingness,
contradictions, sharing and switches along candidate paths. Fitted coefficients convert these and ancestry
features into scores. Further checks compare a proposed individual to competing relatives and test evidence
for absence among remaining candidates. Directed cycles prevent implicated proposals from being used as
parents. Absence requires positive evidence and cannot be inferred simply because all names were withheld.

An exact singleton (`single`, `M1`) excludes every eligible rival complement after setting aside each rival's most
discordant linkage component ([complement exclusion](../../haplotype_reconstruction/science/pedigree/budget/pair_scoring.py),
`pair_scoring.spread`). Because one component is held out per rival, exact `M1` (`single`) release requires at least two
linkage components (`len(ends) >= 2`); on a single component `spread == 0` and singleton exclusion abstains (a partial
naming one parent may still be released). Known released children of the target (`edges[j, 0] == c` or
`edges[j, 1] == c`) are excluded as rival complements, and singleton exclusion abstains (`spread == 0`) when no
eligible rival remains.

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
assertions against the resulting graph. This adjustment only withholds an assertion and never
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

Related candidates can jointly fit a child whose second parent is absent. Before reading the empirical
curve, the score is multiplied by the exponential of a nonpositive penalty. The penalty grows with
differences in estimated generational depth where unordered genotypes recur and with evidence of private
labels, unexplained paths and many singleton assignments. The score is an empirical ranking.
Its scale has no direct kinship interpretation.

If every leading candidate through the second rank, including ties, already has a named child in the
released graph, a conflict concentrated in one component can soften the penalty. Children can share
relatives and observations. This corroboration makes no independence assumption. The multiplier stays
at or below one. With the non-increasing error curve, this adjustment can only withhold sets. It cannot
introduce another candidate or change the named edges. The set curve was fitted before this additional penalty. Its development target required both
the correct named anchor and a true second parent within the first two ranks including ties.
The actual release can include additional candidates when the discordance is localized.
The final joint decision was then tested on independent simulated pedigrees.

For each possible statement the fitted risk curves supply an estimated allowance for error, on the scale
of a fraction. A release must satisfy `RELEASE_ERROR` and the graph and competing-claim checks. The target is
0.001 per issued statement. This is an empirical estimate under the fitted simulation laws. Rates may differ
in populations with different missingness, family structure or errors. The candidate allowances do not form a
posterior distribution. With no observed bins the method abstains throughout.

### How the error target was checked

The six fitted coefficient files and eight empirical curves are versioned with the package. The curves
order the estimates by evidence using monotone regression. The independent check scored final statements
against simulated direct parents after selection and graph withdrawals. It used one independent panel
per observation for each question. Related children are never counted as independent evidence.

On 1,500,000 panels with one target balanced across the three true parental counts, complete answers
were issued for 88,372 targets. Ten were incorrect. Among 35,728 declared zeros, one was incorrect.
Among 14,180 exact singletons, none was incorrect. There were 9 errors among 38,464 pairs and 6 among
19,366 individually named partials, including those subsequently eligible for a set.

The set check counted an entire issuing family as wrong if any set failed. Both experiments removed
a direct parent of a designated last-brood child and omitted earlier sources. Other relatives in the
same family could still have both parents present. One experiment used a broad range of designs.
The other concentrated on 8–10 short chromosomes with low label error to generate more ambiguity.

| Simulated panels | Families with sets | Families with any wrong set | Correct sets / issued | Correct sets / true pairs with a base partial |
| --- | ---: | ---: | ---: | ---: |
| 425,000 broad omissions | 1,174 | 1 | 2,125 / 2,126 | 1.81% |
| 201,278 enriched omissions | 12,000 | 1 | 28,494 / 28,495 | 18.64% |

The enriched experiment stopped at the 12,000th issuing family independently of the errors. The
combined upper bound was 0.0817% for the realized mix of issuing families, using a one-sided
exponential moment bound for independent indicators with different risks. The nine base questions
used exact binomial limits. Each check spent 0.05/11, reserving one share for an earlier failed
set design. The broad experiment alone has an adjusted exact upper bound of 0.641%, so it cannot
establish 0.1% independently. This study used inherited label tracks, missing observations, label
merging and noise. It cannot quantify error on a particular real cross or every upstream failure mode.

Implementation: [science/pedigree/budget/scan.py](../../haplotype_reconstruction/science/pedigree/budget/scan.py),
[decision and graph conditioning](../../haplotype_reconstruction/science/pedigree/budget/graph_release.py).

Cost and scope: the panel scan requires O(N² B) for pairwise masks and O(N³ ceil(B/64)) for donor-pair
comparisons. It keeps dyad tables and a per-worker bit mask rather than an N³ count cube.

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
subsequent analysis, all on the stored sample axis. The [output dictionary](../user/outputs.md#pedigree-tables-and-json) gives the row
meanings and the handling of unused diagnostic tables.

Implementation: [outputs/reports/pedigree.py](../../haplotype_reconstruction/outputs/reports/pedigree.py)
and [view construction](../../haplotype_reconstruction/science/pedigree/budget_release.py).
Cost and scope: O(N + C + L) report rows, where L counts second-parent memberships.

<a id="pd27"></a>
## pd27 Stage orchestration, records, identities and consistency checks

One gather serves the normal and scattered paths. The reader checks the prepared and observed sample axes
and their dependent paintings, observation records and working maps. The genome decision uses separate
contig readers and then one parallel panel scan. Marker counts and identifiers only assign canonical slots
after all assertions have been fixed. The release is published as one schema-16 product.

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
