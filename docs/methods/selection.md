# Local panel selection

The path search and context refits use dosage likelihoods under the [shared observation model](observation.md), with the pilot outlier rate and the shared allele-misread probability.

Selection refits local copying panels with a regularised dictionary objective, then repeats the declared context rounds using assembly-derived proposals. Context can rescue a release only through its explicit witness. N is samples, L block sites, K panel rows, F context rows and S copying states. The bounded search and fixed round schedule do not establish global optimality.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

The candidate bank, path search and tie consensus use one allele coding per contig (the first distinct input nucleotide pair in alphabetical order, the evidence stage's `search_alleles_reversed`); discovery itself codes each site of a block by its cohort-major allele ([di01](discovery.md#di01)). Allele calls and ALT probabilities return in the input coding. The memo uses the search coding across rounds.


<a id="ls01"></a>
## ls01 Copying model and block log likelihood

Evaluate the diploid copying model for a binary panel on the block’s discovery sites. Preserve ordered recurrence products and the direct-division fallback for subnormal normalisers. Missing evidence is neutral. The copying likelihood is distinct from the regularised panel-selection objective. The unexplained copy's stationary mass is the contig's estimate from discovery's fits ([ux01](observation.md#ux01)), which the stage reads with discovery's blocks and passes with every round's settings; it is no setting.

Implementation: [science/selection/__init__.py](../../haplotype_reconstruction/science/selection/__init__.py), [science/shared/copying_model.py](../../haplotype_reconstruction/science/shared/copying_model.py).

Parameters by name: `redraw_rate_per_morgan`, `model`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L S^2); O(N L K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls02"></a>
## ls02 E-step statistics levels (COUNTS, FLIPS, EXACT) and order of summation

Compute COUNTS, FLIPS or EXACT statistics with identical arithmetic for common quantities. Combine lane contributions in ascending sample order independently of worker count. Skip zero-posterior ratio terms. Reuse a cached level only for the same panel/frequencies and when it contains all requested statistics.

An exact one-bit gain is the log of the product of the observed samples' likelihood ratios. The ratios are multiplied in ascending sample order, and a product (or ratio) leaving [2^-300, 2^300] moves into a running log total, so the pass takes one log per founder and site instead of one per sample. The chain is the same for any worker count or lane width.

Implementation: [science/shared/copying_model.py](../../haplotype_reconstruction/science/shared/copying_model.py).

Parameters by name: `LANE_WIDTH`, `LANE_ALIGN`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L K^2); O(K S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls03"></a>
## ls03 Regularised objective J (dictionary code, K prior, frequency prior)

Add the description code, founder-count prior and frequency prior to the likelihood. Without context the description is the code of the panel's rows as an unordered set of haplotypes drawn from the cohort: each row's alleles under the block's cohort ALT frequencies, minus log K! ([the unexplained copy](observation.md#ux01): a founder row and an unexplained sample copy read one law). An allele the data do not determine is priced at the cohort's more frequent allele: the prior's log odds enter the one-bit gains, so the fit moves an undetermined allele there. The frequency term is the log density of a Dirichlet(1 + 1/K) prior on the copy frequencies, whose MAP is the frequency step's one extra count spread uniformly. Without context the objective is discovery's panel score ([di10](discovery.md#di10)) plus this frequency term, the mean over the K rows of log(K f) at the MAP frequencies f. The term is zero when every row has frequency 1/K and negative otherwise: -0.33 nats for K = 4 and frequencies (0.55, 0.25, 0.15, 0.05). Discovery's score has no such term, so the two scores are not one criterion, and two panels within a fraction of a nat can be ordered differently by them. They also reach the price of an allele without an observed carrier by different routes: discovery prices it at the cohort's more frequent allele whatever value its fit left there, while this objective prices the allele the panel holds, which the fit has moved to the more frequent one. Different counts or claimable context rows must be compared with the full selection objective. A likelihood gain alone is insufficient.

Implementation: [science/selection/objective.py](../../haplotype_reconstruction/science/selection/objective.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(K L) without context (the rows' codes). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls04"></a>
## ls04 Context dictionary code: shortest description (edit-ball code, matching of every size)

Compute edit-ball costs for context founders against panel rows. A row is either claimed by a founder (its edit-ball code) or free (its own code under the cohort law, n free rows minus log n!). The shortest description for every number of claims is a minimum-cost matching with row-specific free costs: it runs on the transformed claim costs, edit code minus the row's own code plus the block's largest possible row code (never negative), with the dictionary term -log n! - (rows - n) x that ceiling. Choose the largest number of claims within the description tie tolerance. Canonicalise content for released matching pairs. Matching order and the selection of size are separate rules.

Cache exact descriptions by panel content within each context, independently of frequencies; the bounded memo clears and recomputes exact values when full. Context founders with identical called alleles and called masks deduplicate to a single claimer (first occurrence retained), so locally identical assembled founders cannot claim multiple distinct panel rows at edit-ball cost. One residual-network matching pass on the incumbent supplies exact one-row drop and add sensitivities for screening. This preserves the shortest-description rule and the description tie band.

Implementation: [science/selection/objective.py](../../haplotype_reconstruction/science/selection/objective.py).

Parameters by name: `model`, `DESCRIPTION_MEMO_ENTRIES`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(F K); O(F L); O(min(F, K) (F + K)^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls05"></a>
## ls05 Fixed-K GEM fit (frequency step, GEM flip, exact one-bit escape, ties, stops, canonical output)

Canonicalise the start and alternate a frequency step with allele updates. Accept frequency trials within the allowed objective tolerance; choose the declared statistics level for the current update. Apply positive GEM flips, then an exact escape when required. Preserve the update backstop, stationary test and canonical endpoint.

After the first update, which is always a frequency step (a start's frequencies are a guess, and flips chosen at them can lead the ascent to a worse fixed point), while the current E-step has positive expected flip gains an update is one joint GEM step from that E-step: the frequency M-step together with, at each site, the flip of the founder with the largest gain. At fixed K the objective is a frequency part plus an allele part, and complete-data gains add over sites (not over founders at one site), so EM's bound guarantees a rise of at least the chosen gains without a separate frequency trial: one likelihood pass per update instead of two. A site whose two largest gains tie (`FLIP_TIE`) keeps its alleles; when every gaining site is tied, or the flips would make two rows equal, the single-founder step with its tie rule applies at fixed frequencies. A state without positive expected gains takes a frequency step and then the flip check below.

At a stationary point the exact one-bit gains are computed for every founder and site. All improving flips are applied together, at most one founder per site (the largest gain; a site whose top gains tie keeps its alleles), and the batch is kept only when its exact objective gain reaches the largest single gain; otherwise the half with the larger gains is tried, and finally the single best flip with its tie rule. A frequency-only tail keeps one frequency step per update, each followed by the flip check. The stopping rule requires no improving one-bit flip and no frequency gain above the tolerance.

Implementation: [science/selection/fit.py](../../haplotype_reconstruction/science/selection/fit.py).

Parameters by name: `tolerance`, `FLIP_TIE`, `EXACT_FIRST_UPDATE_MAX_K`, `search`, `update_backstop_base`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L K^2); O(N L K^2 (K + L)). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls06"></a>
## ls06 Trajectory-best selection with frequency-only refit (context rounds)

Track the earliest strictly best selection state over the entire bounded GEM trajectory, including frequency changes. Compare distinct panels after refitting the competing frequencies, and replace the endpoint only on a gain above the decision tolerance. The model and context selection objectives remain separate. Each fit takes at most one new cubic matching per accepted update. The logarithmic update and round limits give a worst-case factor of O(log² K) on the cubic matching cost at fixed block length.

The two refits at a fixed panel, this one and the refit after a run of context snaps ([ls07](#ls07)), are accelerated by squared extrapolation (SQUAREM, Varadhan and Roland 2008, steplength S3): an extrapolated step is stabilised by one EM step and kept only when it is at least as good as the plain EM step. The fixed points are EM's; at low depth, where EM converges slowly, one cycle of three likelihood passes replaces many single steps.

Implementation: [science/selection/fit.py](../../haplotype_reconstruction/science/selection/fit.py).

Parameters by name: `decision_tolerance`, `tolerance`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K^3). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls07"></a>
## ls07 Context snaps (selection-aware one-bit steps after the GEM)

Use at most the smaller of the update backstop and `SNAP_MAX_ITERATIONS` (32) outer snap steps. Batch trials share a further limit of `BATCH_SNAPS_MAX_CALLS` (32) selection evaluations. Build exact one-bit gains, exclude flips that would collide rows, and examine matched context pairs in order. Stop if the largest bound does not clear the decision tolerance. Choose content within the top bound band, score the actual trial, and accept only the required selection improvement.

The proposals are first taken together, at most one per site (the largest bound; a site whose two largest bounds lie within the decision tolerance keeps its alleles). The edit-code parts of the bounds add (one matched pair's saving grows as its distance falls) but the likelihood parts do not, so the batch is kept only when its recomputed selection gain reaches the largest single bound; otherwise the half with the larger bounds is tried, down to two flips, and then the single step. The frequencies are refitted once a run of steps leaves no proposal (the bounds hold at any fixed frequencies), not after every flip, and the steps resume if the refit creates proposals.

Implementation: [science/selection/fit.py](../../haplotype_reconstruction/science/selection/fit.py).

Parameters by name: `decision_tolerance`, `tolerance`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L K^2); O(K^3); O(K^2 L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls08"></a>
## ls08 Proposal generation: drop, merge consensus, add; start de-duplication

Register the incumbent, then generate drops, lexicographic merges and bank-order additions. Skip existing bank rows and deduplicate near-equal frequency starts by first occurrence under the proposal tolerance. A merge may collapse more than one row; a singleton panel has no death/merge proposal.

Implementation: [science/selection/diagnostics.py](../../haplotype_reconstruction/science/selection/diagnostics.py), [science/selection/search.py](../../haplotype_reconstruction/science/selection/search.py).

Parameters by name: `CONSENSUS_TIE`, `PROPOSAL_FREQUENCY_TIE`, `CONSENSUS_CENSUS_WINDOW`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K^2) merges; O(K^3 L) panel copying before canonicalisation; Θ(K^4) frequency-coordinate comparisons when starts share drop row sets. These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls09"></a>
## ls09 Proposal screening: exact scores, merge EM lower bounds, double-removal representatives

Memoise bounds by full panel/frequency content. Select the declared nearest-row and double-removal merge representatives in bound tie classes, score those exactly, and retain bounds for the others. Exact and bounded values enter the same admission ranking; equal bounds do not imply equal exact scores.

All row pairs are offered. A merge whose retained and consensus rows can simultaneously claim their own minimum-cost founders has an exact code by the independent-minima certificate. Other merges, including a consensus equal to a third row (K − 2 rows), enter at an optimistic value: the likelihood bound plus the regularizer at the sorted row-minima lower bound of the description length. This is an upper bound on the all-exact screen value at the same likelihood bound, not on the refitted objective.

Resolve exact codes in batches where the admission cut can depend on them: recompute the tie classes, request unsolved members of the classes examined by the cut, then any unsolved entry within the decision tolerance of their floor. At most `MERGE_EXACT_CODES_PER_ROUND = 128` uncertified starts are resolved per round across both panel shapes. Distinct frequency starts count separately, and a memo hit still consumes allowance; certified codes do not. A batch that fits is resolved whole. A batch that exceeds the remaining allowance is truncated by optimistic value descending, then panel bytes and entry index ascending (the last two reverse under the reversed ranking convention), and resolution stops. Unsolved merges retain their optimistic values under the same whole-class refit cut. Admitted refits are judged by their exact objective.

The allowance is a declared scientific approximation: a binding cap can change the shortlist, search path and selected panel. It is not an error bound. A deliberately sparse, conflicting context selected a different panel with objective 0.226 nats lower than the all-exact screen, with unchanged truth-distance counts. The accepted saved-input A128 replays found equal panels and no binding rounds; they do not establish equivalence when the allowance binds. Search reuse includes the allowance and ranking convention in its identity.

For F = Θ(K), the exact matching term is at most 128 × O(K³). The overall screen remains quartic: certificates cost O(K F) per merge over O(K²) merges, and proposal start de-duplication separately takes Θ(K⁴) frequency-coordinate work when endpoint consensuses repeat drop row sets. Constructing and canonicalising the merge panels includes O(K³ L) panel copying. On the accepted certificate stress input at K = 30, the merge round took about 0.16 s. This measured time is input-specific, not an asymptotic bound.


Implementation: [science/selection/search.py](../../haplotype_reconstruction/science/selection/search.py).

Parameters by name: `decision_tolerance`, `DECISION_MOTION`, `search`, `MERGE_EXACT_CODES_PER_ROUND`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L K^2); O(N L K^3); context screening O(K^3 F) plus at most 128 × O(min(F, K)(F + K)^2); proposal construction O(K^3 L) and start de-duplication Θ(K^4). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls10"></a>
## ls10 Refit admission cut (whole tie classes, whole-class limits per kind)

Form chained decision classes for each proposal kind and admit complete classes up to the target with the hard cap. A leading oversized class can leave a kind with no refits. Refit every admitted start with its own frequencies; no trial means the climb stops.

Implementation: [science/selection/search.py](../../haplotype_reconstruction/science/selection/search.py).

Parameters by name: `refits_per_kind`, `refits_per_kind_cap`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L K^2 (K + L)). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls11"></a>
## ls11 Round winner, same-panel representative, climb stop and round backstop

Check the count-dependent round backstop, rank trial objectives in tie classes, and apply count/content/trial-order secondary rules. Choose a stable same-panel proposal representative from the winning class. A class spanning more than four quanta is value-first, so only exact maxima remain eligible for representation. Apply the same guard when choosing starts, outcomes and released alternatives. Stop unless the winner improves the incumbent by the declared band; a class representative need not be its numerically highest member.

Implementation: [science/selection/search.py](../../haplotype_reconstruction/science/selection/search.py).

Parameters by name: `round_backstop_base`, `round_backstop_per_founder`, `decision_tolerance`, `KIND_ORDER`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L K^3 (K + L)); O(K); O(K + L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls12"></a>
## ls12 Search start: start fit versus incumbent continuation

Fit each start and compare it with the incumbent under the current context. Keep the incumbent fit when an equal panel does not improve sufficiently. If the incumbent is decisively better, try a continuation from its own frequencies, retaining it only for the required improvement.

Implementation: [science/selection/search.py](../../haplotype_reconstruction/science/selection/search.py).

Parameters by name: `decision_tolerance`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: One fitted continuation, and at most one additional incumbent continuation under the specified comparison.

<a id="ls13"></a>
## ls13 Whole-search reuse and block-scoped memoisation

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Reuse a whole search when the retained key for the start, candidate bank, genotype likelihoods, observation mask, rates, founders, unknown mass and search settings agrees. This key excludes the incumbent and memo history: a hit returns the incumbent before continuation. A dependency-complete reuse predicate remains an open design item in the [accretion register](../developer/accretions.md). Context-dependent fits bind context rows and called masks; omitted posterior arrays are reconstructed by the same exact E-step, preserving packed-memo hit/completion precedence. Completed blocks require their persisted initial/L1 memos. That recorded memo route is part of the retained execution contract; replacing it with cold fits or changing memo capacity is not guaranteed to preserve selected endpoints or release.

Implementation: [science/selection/search.py](../../haplotype_reconstruction/science/selection/search.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Memory proportional to retained fit/memo contents; reuse saves otherwise identical fit work.

<a id="ls14"></a>
## ls14 Multi-start selection and outcome comparison (tied alternatives)

Fit and deduplicate multiple starts, select their best decision class and preferred count, then search distinct retained starts in content order. Compare resulting outcomes by the same objective/count policy. Carry distinct tied panels as alternatives; a wide class follows its declared value-first rule.

Contract the full-fit quota by one per additional candidate until the K-dependent minimum.
Large fields first use a short elimination probe. The remaining starts receive the same
nine-iteration comparison, including smaller fields. Preserve whole score classes at the cut.
If the exact marginal-score allowance is exhausted, estimate the difference between the proxy
and the marginal objective at the same K. This ranking proxy can affect admission. The final
comparison uses the fitted objective.

Implementation: [science/selection/rounds.py](../../haplotype_reconstruction/science/selection/rounds.py), [science/selection/search.py](../../haplotype_reconstruction/science/selection/search.py).

Parameters by name: `decision_tolerance`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: One fit per start and one search per distinct retained best-class endpoint.

<a id="ls15"></a>
## ls15 Keep-incumbent hysteresis between rounds

Rescore the incumbent in the new context and retain it unless the attempted outcome clears the improvement tolerance. Retention discards the attempted tied alternatives unless the retained panel is one of them: then the tied-alternative consensus release applies, and a reused incumbent release keeps the consensus withholding of its own round. When the retained panel belongs to the current winning class, the same near-tie taper
applies to its allele probabilities as for a new winner. The taper uses gaps between one and two decision tolerances
from the class leader. If the search starts from the incumbent in place of a weaker start, an unchanged
block can retain the last single winner’s conservative probabilities. Changing context or proposals
invalidates that reuse. Each new blend starts with the fresh fit before any incumbent mask. A block with such competitors repeats
the search on the next round because the whole-block shortcut stores no runner-up. The retained fit
still passes to the next round.

Implementation: [science/selection/rounds.py](../../haplotype_reconstruction/science/selection/rounds.py).

Parameters by name: `decision_tolerance`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: One context-description evaluation and the existing objective comparison.

<a id="ls16"></a>
## ls16 Initial-round starts and bank

Form canonical distinct starts from discovery’s latent panel and tied alternatives, including their mass vectors. Sort complete start identities and use the union of their rows as the bank. The initial round has no incumbent and introduces no population-based parent assumption.

Implementation: [science/selection/rounds.py](../../haplotype_reconstruction/science/selection/rounds.py), [science/selection/bank.py](../../haplotype_reconstruction/science/selection/bank.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Linear in discovery starts and their row/mass content, plus canonical sorting.

<a id="ls17"></a>
## ls17 Context-round proposal completion (tied donors, variant cap)

Drop fully uncalled proposal rows, retain fully called ones, and complete partial rows from every minimum-distance latent donor. Deduplicate donor options and enumerate whole combinations within the variant cap. Overflow discards the ambiguous option family instead of choosing an arbitrary completion.

Implementation: [science/selection/bank.py](../../haplotype_reconstruction/science/selection/bank.py).

Parameters by name: `completion_variant_cap`, `bank`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K_p K L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls18"></a>
## ls18 Bank sources: discovery fixed-K refits, best-scored start sets, released starts

Fit discovery-derived sources on discovery's Option 4B Morgan HMM workspace (passing the block's genetic intervals), reuse complete endpoint keys, and select each source's best-scored families (the panel's marginal likelihood, [di10](discovery.md#di10)) with nested score/NLL classes and the preferred count. Release each start from its per-bin RLE assignments (`BinAssignments` when present), filling only its uncalled candidate positions from its own latent panel. Deduplicate complete row/mass starts before multi-start search.

Implementation: [science/selection/bank.py](../../haplotype_reconstruction/science/selection/bank.py).

Parameters by name: `max_iterations`, `release`, `improvement`, `WIDE_CLASS_QUANTA`, `model` (the fixed-K refits and the panel score at the contig's estimated unexplained copy's mass, [ux01](observation.md#ux01)). Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Fixed-count discovery fits and one forward pass per admitted source panel; cost is bounded by source/start budgets.

<a id="ls19"></a>
## ls19 Bank neighbourhood search by the marginal likelihood and the add-row bank

Fit the completed bank as an initial source, select its best admitted entries by discovery's panel score ([di10](discovery.md#di10), the marginal likelihood discovery's search reads; no BIC), then visit deletion, addition and replacement neighbours in the declared order. Reselect after each round. Stop at insufficient improvement or the count-dependent round/score budget, retaining explicit budget diagnostics. The path search that follows ranks panels by the selection objective of [ls03](#ls03), which adds its frequency term to this score.

A neighbour round proposes every drop, every add of a bank row and every single-row replacement, so its size grows with the bank, which grows at low depth. A round with more than `RACE_MIN_STARTS` (24) novel starts races them: each is fitted for `RACE_PROBE_ITERATIONS` (3) fixed-K iterations, and only the `RACE_KEEP` (16) starts whose short fits reach the best marginal-likelihood selection score (ties at the cut kept whole) are fitted to convergence. The short fits share the workspace's cached transitions with the full fits that follow. This is a stated approximation: a start whose short fit ranks low is not fitted further.

Implementation: [science/selection/bank.py](../../haplotype_reconstruction/science/selection/bank.py).

Parameters by name: `improvement`, `bank`, `model`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K x |bank|); O(K). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls20"></a>
## ls20 Bank budgets: start backstop, family admission at the score cap, round and score backstops

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Apply the start backstop in declared enumeration order. Group novel fitted endpoint keys into families and admit complete NLL classes within remaining score capacity. Preserve first-key retention, including the explicitly reversed keep convention. These scientific backstops cannot depend on memory or cache eviction.

Implementation: [science/selection/bank.py](../../haplotype_reconstruction/science/selection/bank.py).

Parameters by name: `start_backstop_base`, `start_backstop_per_founder`, `score_backstop_base`, `score_backstop_per_founder`, `round_backstop_base`, `bank`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls21"></a>
## ls21 Release rule (one-bit probability, favourable carriers, support) and release reuse

Compute exact per-founder/site evidence from the copying posterior.
The integer supporter report counts observed carriers above one half whose
gain favours the allele by more than the margin. For release, taper count
credit across one probability quantum above one half and one further gain
margin. Favourable carrier mass tapers down to zero at neutral evidence.
Compare the larger of the two totals with the support threshold. An
incumbent stores this same direct support for witness rescue.

Three quantities describe the confidence in a founder allele, and they are not interchangeable.

- The release probability is the posterior of the panel's allele against its one-bit flip given the reads alone: the logistic function of minus the flip's exact data gain, without the founder prior. The rule above applies `min_call_probability` and the supporter rule to this quantity. The released calls are what is published and what the stages after assembly read.
- The stored posterior (the panel's `alt_probability`) comes from the fit's final expectation step. Its flip gain adds the founder prior's log odds at the site ([ls03](#ls03)), so where the cohort's ALT allele is rare an ALT allele has a lower stored posterior than release probability. For an allele private to one of K founders, at cohort frequency 1/(2K), the prior log odds are -log(2K - 1): -3.1 nats at K = 12 and -4.1 nats at K = 30. A flip with a data gain of -3.95 nats and a prior change of +2.93 nats has release probability 0.98 and stored posterior 0.73.
- Assembly's reading ([prepared panels](assembly.md#prepared-panels)) is the stored posterior after its calibration against held-out carriers and failed sites ([di30](discovery.md#di30)), read at `min_call_probability` with no supporter rule.

Neither set of calls contains the other. An allele can be released and still be unknown to assembly: in the example the release probability is above the default level of 0.85 and the stored posterior, 0.73 before calibration, is below it. Assembly can also read an allele that the release withheld for lack of supporters or of release probability.

Implementation: [science/selection/release.py](../../haplotype_reconstruction/science/selection/release.py).

Parameters by name: `min_call_probability`, `min_supporters`, `favourable_margin`, `RELEASE_SAMPLE_BATCH`, `FAVOURABLE_CENSUS_WINDOW`, `release`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls22"></a>
## ls22 Context-witness rescue

Find cells meeting the probability gate but lacking independent confidence. Rescue only cells witnessed by a matched context founder with the same called allele. Record rescued-cell count so the next round cannot incorrectly reuse an evidence-only release.

Implementation: [science/selection/release.py](../../haplotype_reconstruction/science/selection/release.py).

Parameters by name: `posterior_threshold`, `min_support`, `context_refit`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: One context matching over panel/context rows, plus witnessed-site comparisons.

<a id="ls23"></a>
## ls23 Unknown-copy summary

At each observed site aggregate posterior mass into zero, one and two unknown-copy categories. Choose the smallest count whose mass is at least `(1 - unknown_count_band)` times the largest mass: a banded MAP choice among those three categories. Take each sample’s maximum selected count over observed sites and over tied released panels. A sample without depth receives two unknown slots.

Implementation: [science/shared/copying_model.py](../../haplotype_reconstruction/science/shared/copying_model.py), [science/selection/rounds.py](../../haplotype_reconstruction/science/selection/rounds.py), [science/selection/run.py](../../haplotype_reconstruction/science/selection/run.py), [stages/selection/tasks.py](../../haplotype_reconstruction/stages/selection/tasks.py), [contracts/panels.py](../../haplotype_reconstruction/contracts/panels.py).

Parameters by name: `unknown_count_band`, `release`, `model`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Additional reductions within the release E-step; no independent model fit.

<a id="ls24"></a>
## ls24 Tied-alternative consensus release and the next round's representative

Intersect panel row content across tied outcomes, withhold cells where released alleles disagree, keep the least confident alternative's ALT probability (1/2 where the alternatives lie on different sides of 1/2) and take minimum support. Assembly reads a founder allele from this stored posterior at the release level ([prepared panels](assembly.md#prepared-panels)): with the least confident alternative's value it calls a cell only where every alternative's posterior reaches the level on the same side, the agreement the consensus asks of the released calls; the alternatives' mean would call a cell that one alternative holds at 0.99 and another at 0.75. Among rows of equal calls the alternatives' mean ALT probability orders the rows. Maximise unknown-slot uncertainty over alternatives, order rows canonically and recompute unknown mass. The next round sees this conservative release, not every latent alternative.

Implementation: [science/selection/rounds.py](../../haplotype_reconstruction/science/selection/rounds.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: One release per retained alternative and O(K L) consensus work per alternative.

<a id="ls25"></a>
## ls25 Three-round unrolled schedule and context assembly

Execute the initial round and the two declared context rounds, assembling context at the configured fixed levels. Each informative block is selected once per round. An uncovered block gets its current calls as a proposal without context witnesses, claims, trajectory rescue or snaps.

Implementation: [science/selection/run.py](../../haplotype_reconstruction/science/selection/run.py), [stages/selection/tasks.py](../../haplotype_reconstruction/stages/selection/tasks.py).

Parameters by name: `context_levels`, `search`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Three block-selection rounds and two context assembly/refit passes; rounds depend sequentially, blocks within a round do not.

<a id="ls26"></a>
## ls26 Context coverage and component founder rows (de-duplication, template consensus)

Restrict evidence to kept discovery sites, match complete component coverage, and collapse duplicate context rows into consensus templates. Deduplicate and fit in the contig’s canonical allele coding. Context proposals return in input coding. Compute per-site `site_morgans` along the component from the working map and measure adjacent block intervals between endpoint Morgan midpoints `0.5 * (M[start] + M[stop - 1])` (`endpoint_midpoint_intervals`, strictly chromosome-mirror symmetric and immune to skewed SNP density). Skip incompatible coverage explicitly; disagreeing called duplicate alleles yield unknown template cells.

Implementation: [science/selection/context_refit.py](../../haplotype_reconstruction/science/selection/context_refit.py), [science/assembly/alleles/cavity.py](../../haplotype_reconstruction/science/assembly/alleles/cavity.py).

Parameters by name: `redraw_rate_per_morgan`, `model`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K_c L_c log K_c). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls27"></a>
## ls27 Context-refit bin HMM: Morgan cavity sub-bins, emission grid and cavity weights

Partition any component block whose own Morgan span exceeds `cavity_max_bin_morgans` (`0.005` M = `0.50` cM) on a fixed grid centred on its genetic midpoint (`build_cavity_subbins`). Omit empty cells and keep blocks within `0.50` cM as single bins. Adjacent sub-bin transitions use `endpoint_midpoint_intervals`, and within-bin recombination probabilities $\rho_b = 1 - \exp(-r\,\mathrm{span}_b)$ (`block_recombination_probability`) read each sub-bin's own Morgan span `spans_morgans` so flanking gaps never distort $\rho_b$. Construct pair emissions in ascending site order over the sub-bin grid, centre/exponentiate each sub-bin and normalise forward/backward recurrences. A called founder emits its allele, an uncalled founder allele the frequency of the panel's calls at the site, and the background state [the unexplained copy](observation.md#ux01)'s law at its mass, the contig's estimate: one background copy is ALT with the cell's cohort ALT frequency, two draw the cohort genotype. Compute cavity weights on this same sub-bin grid (`_carrier_weights_lanes`): each sample's raw log emissions stay untouched during the linear forward-backward pass (`_redraw_forward`, `_redraw_backward`), and whenever any linear normalisation sum underflows to $\le$ `_MIN_NORMAL` (`sys.float_info.min`) or becomes non-finite, or any edge has tiny or zero redraw floor ($r \cdot \min_{\pi_i > 0} \pi_i <$ `_MIN_EDGE_FLOOR` $= 10^{-50}$), that sample falls back in-place with zero extra workspace RAM to exact log-space forward-backward (`_redraw_forward_log`, `_redraw_backward_log`). When cavity-zipper unmasking runs over duplicate local rows (`cavity_zipper_unmask`), masking decisions remain strictly at the whole-block level (aggregating sub-bin carrier mass by site-weighted mean and summing $\Delta_{\mathrm{own}}$ and $\Delta_{\mathrm{mix}}$ over each block's sub-bins) so duplicate rows never self-leak across sub-bins inside a duplicated block, with a Morgan-scaled frontier iteration budget `zipper_iteration_budget` (`zipper_reach_morgans = 0.05` M = `5.0` cM divided by the median block interval, clamped to `[zipper_min_iterations, zipper_max_iterations] = [10, 40]`, falling back to `zipper_max_iterations` on a 0 cM coldspot). Any duplicated cells remaining unmasked after frontier convergence pass through the post-convergence whole-block two-sided symmetrized excess-mass rescue pass (`_cavity_block_rescue_lanes`, `_allele_class_ids`) and bounded rescue-only verification ([gap-refit](assembly.md#gap-refit)), using strictly-left $L$, strictly-right $R$, and strictly-outside whole-block cavity $C$ symmetrized densities $m(i, j) = \frac{1}{2}(M[i, j] + M[j, i])$ (zero false credit on exchangeable $(t, t)$ homozygotes, full credit on diploid $(r, t)$ IBD heterozygotes, and black-hole rescue when all members of a duplicate equivalence class were unmasked) gated by `rescue_flank_excess` (`GAP_REFIT_RESCUE_FLANK_EXCESS`), `established_carriers`, and positive whole-block $\Delta_{\mathrm{own}}$ and $\Delta_{\mathrm{mix}}$. Background-count summaries aggregate sub-bin MAP counts to block level by maximum and remain diagnostic; no memory route may change the recurrence or candidate set.

Implementation: [science/selection/context_refit.py](../../haplotype_reconstruction/science/selection/context_refit.py), [science/assembly/alleles/cavity.py](../../haplotype_reconstruction/science/assembly/alleles/cavity.py), [science/assembly/alleles/gap_refit.py](../../haplotype_reconstruction/science/assembly/alleles/gap_refit.py).

Parameters by name: `redraw_rate_per_morgan`, `cavity_max_bin_morgans`, `zipper_reach_morgans`, `zipper_min_iterations`, `zipper_max_iterations`, `rescue_flank_excess`, `context_refit`, `model`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L_c S^2); O(N L_c); O(N B_sub S^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls28"></a>
## ls28 Context-refit site release, fallback and proposal construction (multiplicity, witness)

Compute site-release marginals per sub-bin. Test each cell's posterior,
support and residual uncertainty. Multimodality remains a diagnostic.
For a single carrier, score the competing partners using their posterior
weights. Taper support as a second sample or an unknown partner approaches
the strongest one. Within a contiguous run of the same carrier, each
sub-bin contributes its signed log likelihood ratio multiplied by the
product of the dominance weights between it and the target, including
both endpoints. Two directional passes give these totals in linear time.
A zero weight separates the flanks and a fully supported run pools all
its evidence. Shrink the posterior toward one half near the non-dropout
threshold before testing the release level.

Prefer released refit calls, then retained calls, then eligible template fallback. Deduplicate local rows, combine witness masks and carry multiplicity into context proposals; the context dictionary code ([ls04](#ls04)) collapses identical local rows and called masks into a single claimer.

Implementation: [science/selection/context_refit.py](../../haplotype_reconstruction/science/selection/context_refit.py).

Parameters by name: `posterior_threshold`, `min_support`, `MAX_EXACT_BITS`, `SITE_CERTAIN_NATS`, `SITE_BALL_CONFIGURATIONS`, `SITE_BALL_MINIMUM_RADIUS`, `SITE_SHELL_GUARD`, `SITE_IMPROVEMENT`, `SITE_HALF_BAND`, `context_refit`, `release`, `tolerance`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N 2^K_c); O(N K^2); O(N (m² + 2^MAX_EXACT_BITS)). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ls29"></a>
## ls29 Recorded proposal summaries (per-bin background counts, combined posterior and support)

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

For context refit diagnostics compute the posterior mean number of
background copies, including each bin's own observations. Average sub-bins
in proportion to their site counts. Retain separate integer MAP reports
for the selected local panel. Record the means, combined posterior and
support alongside the in-memory proposal. Downstream selection consumes the declared calls, founders and witness fields; these additional summaries do not alter admission or release.

Implementation: [science/selection/context_refit.py](../../haplotype_reconstruction/science/selection/context_refit.py).

Parameters by name: `BACKGROUND_COUNT_BAND`, `HALF_CENSUS_WINDOW`, `context_refit`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Linear in generated context-bin summaries.

<a id="ls30"></a>
## ls30 Round execution, scheduling, records, identities and resume

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Schedule independent block work from checked inputs, storing the round’s proposals and outcomes through typed adapters. Reassemble by block index and resume only compatible publications. Resource estimates and task completion order do not select proposals or change scientific budgets.

Implementation: [stages/selection/records.py](../../haplotype_reconstruction/stages/selection/records.py), [science/selection/rounds.py](../../haplotype_reconstruction/science/selection/rounds.py).

Parameters by name: `TASK_WORKSPACE_BASE_BYTES`, `SEARCH_GROWTH`, `context_refit`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Storage proportional to fits and persisted round memos; block results assemble in index order. In the recorded graph, round continuations and gathers retain outcomes and releases without memo dictionaries. A feedback block loads its predecessor's identity-checked memo immediately before fitting, preserving every cache entry and the original hit/completion order. Its complete new memo is published before its block record, then omitted from the result returned to the gather. Partial-round resume reads existing block records without decoding unused memos; completion still checks every promised memo record. Direct in-memory round callers retain their existing memo-carrying interface.

The copying-model preparation borrows read-only views of the task's private block likelihood and observation arrays instead of making another evidence copy. Neutralisation remains in the block task, and preparation never changes the caller's flags or values. Emission tables, likelihood precision, trajectories and all scientific comparisons are unchanged.

A session may carry an `AssemblyEvidenceSource` instead of an already materialised assembly view. Initial selection and rounds with published context proposals do not construct assembly scoring/neutral copies. A missing context assembly materialises the source at that consumer, while the selection block tasks continue to use their original founder-view float64 evidence.

<a id="ls31"></a>
## ls31 Diagnostics: tie counters, valley census, summaries and reports

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Return typed tie counters, search summaries and optional census information to the stage layer. Render reports from those records. Keep diagnostics separate from the incumbent, input key and context-rescue state that really do affect later decisions.

Implementation: [science/selection/__init__.py](../../haplotype_reconstruction/science/selection/__init__.py), [science/selection/context_refit.py](../../haplotype_reconstruction/science/selection/context_refit.py), [science/selection/diagnostics.py](../../haplotype_reconstruction/science/selection/diagnostics.py), [stages/selection/tasks.py](../../haplotype_reconstruction/stages/selection/tasks.py), [science/selection/rounds.py](../../haplotype_reconstruction/science/selection/rounds.py).

Parameters by name: `DECISION_MOTION`, `search`, `release`, `context_refit`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Counters are small; optional gain census can require O(N K L) values.
