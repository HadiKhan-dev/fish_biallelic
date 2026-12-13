# Pedigree scoring and release

The decision sees prepared local founder classes and the corresponding painted paths for every sample.
Every other sequenced sample is an eligible parent. A name supplies an identifier and breaks exact ties in
slot order. No cohort or sex label supplies evidence.

The run and scatter commands share one [decision](#pd18). The [material summary](#material-units) and
[map-scale estimate](#map-scale) describe the input data. See [PD25](#pd25) for output semantics and
[PD27](#pd27) for the checked graph.

N denotes samples, C contigs, B bins, M selected markers and S source states.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="material-units"></a>
## Material summary

The reference-resolution repaint on the refitted founders supplies the ordered components. The stage records
the working map length U over their informative spans. A selector switch probability theta contributes
`-0.5 * log(1 - 2 * min(theta, 0.499999))` Morgans per boundary. Gaps between components contribute zero.
Nominal units follow `unit_morgans` and `tail_morgans` for descriptive reporting. Neither U nor the number
of nominal units is an input to the trained classifier or a release threshold. Information can still change
with the number and extent of observations. Short panels may leave many questions unresolved.

Each component restarts its trajectories. Within a bin, paths with identical selected-marker alleles are
pooled into a local class, and unknown painted labels stay unknown. The classifier receives these local
classes and the corresponding trajectory labels, the component sizes and the number of contributing contigs.
It can exploit path continuity without treating a pair of identical within-bin haplotypes as distinguishable
ancestors. See [the prepared adapter](../../haplotype_reconstruction/stages/pedigree/prepare.py),
[local class pooling](../../haplotype_reconstruction/science/pedigree/junctions.py) and
[the view construction](../../haplotype_reconstruction/science/pedigree/budget_release.py).

<a id="map-scale"></a>
## Map scale

The early [relatedness estimate](relatedness.md#rl20) can change the working map before discovery with
`adopt`. Both `veto` and `ignore` keep the configured map. The following painting-based estimate is
diagnostic in every mode. The pedigree uses the supplied prepared panel once.

**Estimate (er).** One genome-wide rate r in cM/Mb, from the released paintings of the relatedness families of at
least two members. For each member (the target) and painting component, the other carriers (members and the
family's sequenced slot samples, firm stage-1 tracks only) define a frame wherever they show four parental classes
with four distinct bin keys and exactly one supported 2 + 2 split; consecutive frames are linked by shared classes
into the two parents' homologue chains (a link across an undetermined stretch needs both classes shared). The frame's
emission is the painting's own pair emission of the target for the four full-sib configurations (power 1, at the path
strength, ratios to their maximum), mixed with a misfit column (the mean over all state pairs) at a weight delta fitted
by maximum likelihood on the 4-state chain. The estimate maximises the composite likelihood of every frame sequence
under an error-run chain: the hidden pair (true transmission state, shown state), the true state following the Haldane
chain of the target's two meioses at r per Morgan of physical distance x 1e-8, error runs starting with probability
eps and ending with probability xi per frame (profiled; eps = 0 is the plain chain). With the painting's read state
every one of these chains carries the target's read class (below). A relationship guard first removes
members whose evidence is not full-sib like: a pair test (the full-sib IBD-count chain must beat the half-sib and
parent-offspring chains by `guard_nats`, each at its own best rate; a member is kept when it passes with at least half
of the others) and an iterative target test (tracks that may leave the parents' classes; a removal needs a gain above
`guard_nats` and at least `target_share` posterior non-full-sib frames; the parental switches follow the same Haldane
process in both models, so the test does not select on a sib's crossover count). Both tests use
`RELEASE_LOG_ODDS` for `guard_nats`.

- **Read state.** The target's state carries its read class in the physical transmission frame. Homologue 1
  carries the first parent's transmitted copy and homologue 2 carries the second parent's copy. The ordered pair
  \((x, y)\) contributes the painting's tempered bin operator at path strength, the D5 correction for that pair,
  and the scalar bin ratio to the best of the four full-sib configurations. Clip the scalar log ratio at 300
  before adding the correction. All symbols share one scale independent of the model and the incoming row.
  Mirror pairs exchange the own homologue classes and leave the foreign class in place. The misfit symbol averages
  all unordered pairs and gives their two orientations equal weight. An outside symbol averages the labels
  outside the four parental labels. Two outside slots draw independently with replacement.
  Between successive frames, compose the unweighted read transitions through the strictly intervening bins.
  The next frame owns its incoming site transition. A frame at a sequence cut starts with the label-free marginal
  advanced from component entry to the beginning of that frame's gap. Independent sequences start their own
  read state. These frame actions supply the full-sib profile, the target guard and its posterior, and the
  error-run segment likelihoods. A small fixed-width cache holds exact mixtures of the same actions.
- **What it estimates.** The event-weighted mean recombination rate of the meioses of the sibships that give frames.
  In a multi-generation cross those may be one generation's meioses (in a real cichlid cross 175 of 181 expected
  events came from two sibships). This is a statement about which sibships give frames, not about parentage.
- **Bias of the painting estimate.** On held-out simulations the adopted estimates read 0.85 to 1.08 of
  the generating rate. The bias depends on the rate: about -5 % at 5 to 8 cM/Mb, but approximately unbiased at
  2 cM/Mb, where seven genomes read 0.95 to 1.08 (mean +0.2 %; up to +8 %). Rerunning those seven genomes with a
  correct configured map (2 instead of 5 cM/Mb; same meioses) moved the estimate by -0.4 % on average (-3.2 % to
  +2.7 %): the high readings at 2 cM/Mb are the estimator's own, not a pull towards a too-long configured map. The
  simulations follow Haldane's model; under crossover interference the chain over-reads by about 2 to 5 % (an
  untested bias on real data, in the risky direction). The estimate is therefore not a conservative (low) reading at
  low rates. The pipeline reports this estimate for interpretation only.
- **Material units for the interval.** Stage 1 fits the preliminary recombination rate `er_p1` and misfit
  weight `delta` on the fine rate grid (`frame_loglik`), then scales frame coordinates to Stage-1 realized Morgans
  (`pos * 1e-8 * er_p1` on map-free contigs, and linearly rescaling file-map spans to `er_p1 * 1e-8 * p_span` when
  `er_p1` is finite and positive) before cutting equal-material units (`unit_segments`, `MaterialParameters.unit_morgans`
  and `tail_morgans`, configured contig order, no gap between contigs), while retaining per-frame error-run nuisances
  (`error_run_starts`, `error_run_ends`). Scaling units by `er_p1` ensures a 5x–10x too-low fallback rate cannot
  compress `unit_count` below `minimum_interval_units` (disarming `map_scale`) and a 5x too-high fallback rate cannot
  shatter units. Each unit holds the exact split of every sequence's forward log-likelihood into per-frame predictive
  terms summed per unit (their sum is the sequence's log-likelihood). No count of chromosomes or contigs decides
  anything.
- **Family consistency.** z_f = d_f / sqrt(phi_f (v_f + v_rest)), d_f the log difference between a family's own
  estimate and the others', v the profile-curvature variances (both read the families' totals), phi_f the
  family-within-unit deviance per degree of freedom of the other families (floored at 1): in each unit, twice the
  gain of one rate per family over one common rate, with one degree of freedom per family with frames there less
  one. z is referred to t(df) at a Bonferroni level `consistency_alpha`; the most deviant family is dropped above
  `drop_margin` z_crit (three or more families) and the test repeats; any remaining |z| > z_crit makes the estimate
  inconsistent. Null calibration (pure families of simulated genomes, 4.21): 1 of 65 development genomes refused,
  the same genome as on contig strata, and 1 of 126 simulated genomes; of the 400 development null families, 5.2 %
  lie beyond the t(df) 0.975 quantile and 1.0 % beyond its 0.995 quantile: no excess false-refusal was observed
  relative to contig strata on these simulations; independence of the units and exact t calibration are not
  established (the t reference is an empirically checked approximation). Against contig strata, units add degrees of freedom (median 81 against 32)
  and detect a shifted family at least as often; no gate decision changed on those genomes.
- **Interval.** A crossed percentile bootstrap (`bootstrap_replicates`, fixed `bootstrap_seed`) of families and
  material units. At least `minimum_interval_units` units and two families are needed.
- **Adopted** (the stricter diagnostic quality flag) requires an interior estimate, at least `minimum_events`
  expected crossovers on the kept families (2 x frame span x r), 95 % half-width at most `maximum_half_width`, at
  least two families with frames, consistent. **Usable** is a diagnostic flag requiring consistency, two families, not at a grid edge, at
  least `usable_minimum_events` expected crossovers and an interval whose lower end lies above the grid floor.

**Map files.** The estimate is fitted on the map-free contigs only: it must estimate the fallback rate, the quantity
it stands in for, and file contigs (another, varying rate) would contaminate it. Frames on map-file contigs, inside
the files' knots, give a diagnostic instead: the same chain on file-map coordinates estimates the ratio of the painted
crossover rate to the file map's, with a warning when its interval excludes 1. A genome fully covered by map files has
the same map under every mode.

**Reporting.** The painting estimate and its quality checks appear in `pedigree/summary.json` with the
`diagnostic` route. A discrepancy with the supplied map may warrant investigating painting quality.
The warning and estimate never force a pedigree decision or a second estimator pass.

Implementation: [science/pedigree/map_scale.py](../../haplotype_reconstruction/science/pedigree/map_scale.py)
and [stages/pedigree/map_scale.py](../../haplotype_reconstruction/stages/pedigree/map_scale.py).

<a id="pd17"></a>
## pd17 Material reach and the material statement

The reach report gives the observed working length, nominal units and the budgeted release statement described
[above](#material-units). The two length cut values are absent. No preflight warning can determine whether a
parent will be released before the prepared data have been assessed.

Implementation: [science/pedigree/budget_release.py](../../haplotype_reconstruction/science/pedigree/budget_release.py).
Cost and scope: O(B) over the prepared layouts.

<a id="pd18"></a>
## pd18 State and exact-configuration release

Each sample can receive one statement. An exact pair names both observed parents. A singleton names one and
asserts the other is absent. A zero asserts that neither parent is present. A partial names a parent but
leaves the total count open. A second-parent set names one anchor, confirms that both parents are
present and gives an unordered set of alternatives for the other identity. Withholding makes no claim.

For a second-parent set, success requires three facts together. Two parents are present in the panel,
the anchor is one of them, and the other belongs to the reported set. The joint risk covers this entire
statement. It gives no candidate an individual release probability. When no set can be released, the
ordinary partial may still name one parent with a count range of one to two.

The model enumerates every pair of eligible donors using bit sets over the jointly observed bins. It retains
their best residuals, closest competition and evidence by donor. Dyad summaries track missingness,
contradictions, sharing and switches along candidate paths. Fitted coefficients convert these and ancestry
features into scores. Further checks compare a proposed individual to competing relatives and test evidence
for absence among remaining candidates. Directed cycles prevent implicated proposals from being used as
parents. Absence requires positive evidence and cannot be inferred simply because all names were withheld.

An exact singleton (`single`, `M1`) excludes every eligible rival complement after setting aside each rival's most
discordant linkage component ([complement exclusion](../../haplotype_reconstruction/science/pedigree/budget/complement.py),
`complement.spread`). Because one component is held out per rival, exact `M1` (`single`) release requires at least two
linkage components (`len(ends) >= 2`); on a single component `spread == 0` and singleton exclusion abstains (a partial
naming one parent may still be released). Known released children of the target (`edges[j, 0] == c` or
`edges[j, 1] == c`) are excluded as rival complements, and singleton exclusion abstains (`spread == 0`) when no
eligible rival remains.

For absence, a low estimate from any single score supplies a rank. A seventh calibration curve evaluates
the combined selection on the remaining eligible samples. The final allowance is at least the smallest
individual estimate. The absence check uses the named graph before the final competition adjustment.

The [competition adjustment](../../haplotype_reconstruction/science/pedigree/budget/competition.py) can
increase the risk of a pair or an individual parent when the panel supports competing paths. It uses
the frequency of labels private to one sample, unexplained dyads, differences in estimated generational
depth and sharing of unordered genotypes. Evidence of transmission and independent support for the
same pair mitigate the adjustment. The scales describe graded penalties and do not classify the panel
or choose a different estimator.

When this adjustment withdraws a pair, it can also invalidate the inferred direction behind a singleton.
Any withdrawn name can remove a reverse-direction exclusion supporting a zero. Such dependent answers
become unresolved even if their own candidate allowance remains small. The competition adjustment can only withhold
answers. It never substitutes a different name or count.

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
See [set proposal and release](../../haplotype_reconstruction/science/pedigree/budget/second.py).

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

Implementation: [science/pedigree/budget/panel.py](../../haplotype_reconstruction/science/pedigree/budget/panel.py),
[decision](../../haplotype_reconstruction/science/pedigree/budget/decide.py) and
[graph conditioning](../../haplotype_reconstruction/science/pedigree/budget/postgraph.py).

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
after all assertions have been fixed. The release is published as one schema-15 product.

The derivation includes Python source dependencies, fitted coefficient and curve contents, the budget,
the tie direction, ordered samples and contigs, the numerical policy, the preparation and evidence identities,
and the map diagnostic referenced by the report. A matching resume needs no model fit or panel scan. Phase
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

**Label posterior:** bin-local founder class posterior summaries; see [Material summary](#material-units).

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
