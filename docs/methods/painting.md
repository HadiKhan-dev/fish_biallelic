# Painting and label continuity

Painting uses a diploid copying chain over founder trajectory classes with a background law and panel-error fidelity states. Run calibration selects the outlier mixture and evidence divisor. Named track release, local allele equivalence and switch intervals express different claims. N is samples, L sites, B bins and S track states. Label continuity precedes the final decode and never reads pedigree truth.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="pr01"></a>
## pr01 State alphabet: selected sites, trajectory classes, BACKGROUND law, anchoring, public ids

Form trajectory-equivalent row classes on selected sites, preserve first-appearance class order, and introduce the declared background state. Determine which classes are anchored and error-capable before constructing public state IDs. Class IDs are local indices, not founder identities across components.

Implementation: [science/painting/states.py](../../haplotype_reconstruction/science/painting/states.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(K L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr02"></a>
## pr02 Painting bins: layout, centres, bp edges

First split selected sites into max(1, L // reference_snps_per_bin) near-equal reference windows. Split each full reference window into reference_snps_per_bin // snps_per_bin near-equal fine bins; a component shorter than one reference target uses max(1, L // snps_per_bin) fine bins. Consecutive fine-bin groups therefore exactly match the reference decode, including unequal site counts. Compute centres and half-open bp edges from the declared coordinates. Binning is deterministic and does not follow task windows or sample batches.

Implementation: [science/painting/states.py](../../haplotype_reconstruction/science/painting/states.py).

Parameters by name: `snps_per_bin`, `reference_snps_per_bin`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(L_s). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr03"></a>
## pr03 Local allele-equivalence keys and multi-member states

Partition trajectory classes by local allele equivalence within each bin and assign the smallest class index as the equivalence key. Preserve multi-member states for release. Local equality does not establish chromosome-wide row identity.

Implementation: [science/painting/states.py](../../haplotype_reconstruction/science/painting/states.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(C L_s); O(B S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr04"></a>
## pr04 Tempered binned emissions (robust site emission, informative sites and eligibility, design effect, windowed construction, packing)

For each sample/pair/bin, sum robust centred site logs in site order and divide by 1 + max(n_w - 1, 0) r, where n_w is that sample’s informative-site count over the whole reference window. A reference window consists of g = reference_snps_per_bin / snps_per_bin consecutive fine bins, starting at the component’s first bin; the final group may be shorter. The fine target must divide the reference target. Whole-reference storage windows and sample tiles preserve the values, including label-continuity parts of bins. Defaults are 25 selected sites per fine bin and 100 per reference window. Informative-site counts accumulate in int64. NumPy’s internal int64 input conversion belongs to the sample/window workspace and is bounded by that window. The run-calibrated divisor d gives r = (d - 1) / (reference_snps_per_bin - 1).

Implementation: [science/painting/emissions.py](../../haplotype_reconstruction/science/painting/emissions.py), [science/painting/hmm.py](../../haplotype_reconstruction/science/painting/hmm.py), [stages/painting/tasks.py](../../haplotype_reconstruction/stages/painting/tasks.py).

Parameters by name: `observation_fit_folds`, `reference_snps_per_bin`, `emission_log_floor`, `divisor_grid`, `calibration_folds`, `INFORMATIVE_SPREAD`, `WINDOW_BYTES`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L_s S(S + 1)/2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr05"></a>
## pr05 Label-level copying process (painting/transitions.py)

Construct the label copying process from map distance, ancestry-change rate and the declared stationary label law. Use the same transition expression for fitting and decoding. A zero-length interval and a long interval retain their explicit boundary behaviour.

Implementation: [science/painting/transitions.py](../../haplotype_reconstruction/science/painting/transitions.py).

Parameters by name: `MINIMUM_SWITCH_PROBABILITY`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr06"></a>
## pr06 Class x fidelity copying chain (track states, transitions, initial law, structured emissions)

Augment each copying label with its permitted faithful/panel-error states. Label changes follow the copying process; within-label error entry/exit follows the fidelity chain. Combine two ordered tracks into the diploid state and initial law. Error states describe panel mismatch, not extra inferred founders.

Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py).

Parameters by name: `ENTRY_BOUNDS`, `EXIT_BOUNDS`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n B S'^2); O(K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr07"></a>
## pr07 Exact scaled forward-backward of the chain (expected statistics, label-pair posterior masses)

Run scaled forward/backward recurrences in fixed within-sample order, computing expected transition statistics and label-pair posterior masses. Scale every step consistently. Samples may run independently, but reductions across samples use the declared estimator order.

Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(n B S'^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr08"></a>
## pr08 Copying-model estimator: fixed EM updates of (rho, a, b), M-step searches, named log-grid rounding; estimation batches

Start from the named copying/error parameters and execute the fixed number of EM updates. Each E-step supplies both the rate and error updates; use the fixed grid/refinement and bounded searches with their stated tie preferences. Round final estimates to the named natural-log grid. Sample reductions follow sample order independently of memory batches. Run-level calibration, described below, supplies the outlier mixture and divisor before each component's final fit.

Neither M-step lowers its part of the expected complete-data log-likelihood, and the tempered emissions do not depend on (rho, a, b), so the log-likelihood never falls in exact arithmetic. A fall of more than `EM_DECREASE_RELATIVE` times its magnitude plus `EM_DECREASE_NATS`, or a log-likelihood that is not finite, means a numerically corrupted E-step: the fit raises an invariant error instead of returning a model. Rounding moved the recorded fits of the 4.23 runs by at most 5.6e-16 relative; the corrupted TroMau label-strength fits of the first QC A repair fell by 1.2e-4 to 3.9e-4 relative and collapsed to a boundary point.


Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py), [stages/painting/tasks.py](../../haplotype_reconstruction/stages/painting/tasks.py), [science/painting/run.py](../../haplotype_reconstruction/science/painting/run.py).

Parameters by name: `initial_switch_rate`, `initial_error_entry`, `initial_error_exit`, `estimation_iterations`, `estimate_grid`, `RATE_BOUNDS`, `ENTRY_BOUNDS`, `EXIT_BOUNDS`, `EM_DECREASE_RELATIVE`, `EM_DECREASE_NATS`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L_s S^2/2); O(N B S'^2); O(B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr09"></a>
## pr09 Chain Viterbi with the stated tie rule under both traceback conventions

Decode both conventions with the structured two-track Viterbi recurrence. Apply the same-label/fidelity and label-change candidate rules before centring scores. Ties use the declared Viterbi policy and traceback convention; the decoder does not replace them with a generic argmax.

The read-state search retains one prefix per ordered track pair with its log score and normalized read-class
vector. Each destination ranks those prefixes using the copying transition and a class contraction with its bin
operator. The reverse convention transposes both operators and contracts the original first bin against the entry
class law.

Two linear copying maxima find the leaders of total, own, foreign and individual class masses. Each destination
scores the total, own and foreign leaders, the own-class leaders, and the foreign leader with the largest weighted
residual. It also scores itself and the preferred prefix in the scalar copying tie band. The full marginal score
and declared tie preference select its parent. The largest offered mass is at least $1/D$ of the unrestricted peak
over the previous bin's retained prefixes, where $D$ is the read class count.

Traceback starts from the preferred terminal state. At each edge it contracts the fixed suffix through the current
bin and scores it against all retained prefixes. The seed parent stays if its score lies in the tie band.
Each replacement improves the score of the full path with that suffix. This conditional search can miss the global
marginal optimum.

Cost and scope: for $S'$ track states and fixed own-class width, the search and traceback take $O(S'^2 D + S'^3)$ work per bin
in addition to the site transfers. Retained prefixes take $O(B S'^2 D)$ space per sample. The decoder uses the
read-state sample batches.

Implementation: [science/painting/read_chain.py](../../haplotype_reconstruction/science/painting/read_chain.py).
Parameters by name: `VITERBI_TIE`. See the [parameter reference](../reference/parameters.md) for the tie band.

<a id="pr10"></a>
## pr10 Parsimonious track order of decoded paths and painted switch counts

Walk decoded track pairs left to right and choose the parsimonious ordering by homologue changes, then visible changes under the fixed tie rule. Accumulate the gauge swap and count biological label switches. Pure track swaps are gauge and must not inflate switch counts.

Implementation: [science/painting/hmm.py](../../haplotype_reconstruction/science/painting/hmm.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(n B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr11"></a>
## pr11 Switch intervals, combined candidate masks of both conventions, canonical track order

Combine candidate masks from both traceback conventions, identify switch intervals, and assign a canonical track order from unordered masks. The smaller mask supplies the declared gauge representative. Interval ambiguity is preserved, not converted to a confident single-row track.

Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py).

Parameters by name: `MAXIMUM_MASK_STATES`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n L_s); O(n B); O(n B S^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr12"></a>
## pr12 Release posteriors qF and qAF (min over the two conventions' Viterbi pairs)

Compute the faithful Viterbi-pair posterior qF and its local allele-equivalence posterior qAF, and take the conservative value over the two conventions. These values feed staged release; they do not independently create a new acceptance threshold.

Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(n B S'^2); O(n B S^2 S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr13"></a>
## pr13 Release rule: staged gate, statuses, member sets, direct support, released switch counts

Apply the faithful unordered-pair gate first, then the locally allele-equivalent direct-support gate. Assign local, interval, low-posterior and ineligible statuses in the declared precedence. Use inclusive continuous posterior thresholds without a tie band. An interval cannot release a bin that failed the staged rule.

Implementation: [science/painting/release.py](../../haplotype_reconstruction/science/painting/release.py), [stages/painting/tasks.py](../../haplotype_reconstruction/stages/painting/tasks.py), [science/painting/run.py](../../haplotype_reconstruction/science/painting/run.py).

Parameters by name: `minimum_release_posterior`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N B); O(N B + B C). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr14"></a>
## pr14 Decoder execution: memory-granted sample batches and the packed-emission cache

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Choose resident packed emissions or whole-bin windows using the supplied storage capability and dimension-based workspace plan. When the evidence offers resident copies, each component's evidence at its panel sites (codes and likelihood dictionaries) is read once into memory under the emission budget, whenever the estimate and the decode keep the packed emissions they would keep without it, so that every emission build of the component is an in-memory parallel gather. The copying-model estimate (pr08) reads the same tempered emissions in each of its updates, since they do not depend on (rho, a, b). When their packed form fits the remaining cache budget, they are built once and unpacked for each update. The values are the same: the ordered-pair emissions are written symmetrically. The estimate releases them before label continuity. Label continuity's part emissions are kept for the whole relabelling search under the same budget, because a candidate relabelling only remaps states; each candidate check then re-decodes without rebuilding emissions. When every sample batch's part emissions do not fit, the batches that fit are kept, and the component's selected evidence (each sample's genotype-likelihood codes at the selected sites and its likelihood dictionary, far smaller than the emissions) is read once into memory under the same budget (the leading batches that fit, when the whole copy does not), so that rebuilding a batch is a parallel in-memory gather and emission kernel; one rebuild serves several candidates, the next ones in ranked order being decoded from it after a candidate fails (1, 2, 4, ... per iteration, reserving allowance for decoded results still waiting), and they count as checks only when the search reaches them. The search, its checks and its outcome are the same. Progress records make an interrupted painting resumable: each component's copying model, its label-continuity outcome and every decoded sample batch are published as soon as they are final, under the painting's derivation, and a resumed painting reads them instead of recomputing (a restored decode leaves the packed-emission cache out, which later stages rebuild). Decode each sample with identical kernels and site order. Cache presence and batch size affect work only; packed arrays are reconstructible from the recorded model/evidence. Release-only decoding arrays end at the component release boundary; the next component retains only the published product and its original cache entry.

Implementation: [stages/painting/tasks.py](../../haplotype_reconstruction/stages/painting/tasks.py), [stages/painting/compute.py](../../haplotype_reconstruction/stages/painting/compute.py), [science/painting/run.py](../../haplotype_reconstruction/science/painting/run.py).

Parameters by name: `EMISSION_CACHE_MAX_BYTES`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L_s S^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr15"></a>
## pr15 Label continuity set-up: link points, movable classes, bin parts, capability table, sample batches

Construct eligible link points, movable classes, split-bin emissions and the transposition capability table. Split-bin parts retain the whole-bin design-effect denominator. Process sample batches in index order; caching a complete batch is a performance choice, not an admission decision.

Implementation: [science/painting/label_continuity.py](../../haplotype_reconstruction/science/painting/label_continuity.py).

Parameters: supplied typed inputs and the painting parameter record; batching uses the supplied execution capability. This unit has no independent byte allowance.

Cost and scope: Per-sample label-continuity memory is O(S²(B + links)) plus switch-count/message/scoring scratch; batching bounds the simultaneous sample set.

<a id="pr16"></a>
## pr16 Label continuity screen: max-product link messages and exact transposition gains (label-level process)

Use left/right max-product messages to score exact label transpositions at each link. Separate unaffected states from affected rows/columns, then sum per-sample gains in canonical order. The screen ranks repair candidates but makes no released ancestry call.

With the read state enabled, the screen and provisional switch counts use scalar bin-part emissions. The
final verification decodes the proposed row order with the full read-state builder and compares its switches
with the scalar baseline count. The candidate check budget below bounds the search. In paired replays across
famhs, longbc, seed, bc8, std and TroMau (57 contigs), screening with path-strength read matrices and checking
both panels with the read-state decoder produced identical ordered row maps, genotype calls and painting
switch counts. The read-aware arm's selected held-out log score on TroMau was 526 nats lower at the same
divisor.

Implementation: [science/painting/label_continuity.py](../../haplotype_reconstruction/science/painting/label_continuity.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N B S^2); O(links N (S^2 log S + C^2 S)); O(links N S^3). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr17"></a>
## pr17 Label continuity decision: ranking in tie classes, leftmost placement, painted-switch acceptance, competing repairs, iteration

Admit candidates meeting the named switch-gain gate, rank gain tie classes, and move equivalent repairs to their leftmost placement. Test actual painted switch gains and the loser/winner criterion before acceptance. Group the ranked tie peers once per iteration without changing their order or ambiguity rule. Ranked candidates and tie peers share `label_continuity_check_budget` charged checks per iteration. Capability-changing peers are rejected without a decode or charge, even when that budget is spent; cached verdicts also need no charge. An acceptable peer makes its class ambiguous. If a distinct, unchecked, capability-preserving peer remains when the budget is spent, withhold the undecidable repair, end the search, flag `check_budget_reached` (ContinuityBudgetReached in the painting model table), and record `painting.relabel_class_budget`. This conservative outcome can withhold a correct repair whose class needs more checks than the budget. Recompute scores and candidate checks after each accepted repair until none qualifies; there is no fixed iteration cap.

Implementation: [science/painting/label_continuity.py](../../haplotype_reconstruction/science/painting/label_continuity.py), [core/ties.py](../../haplotype_reconstruction/core/ties.py).

Parameters by name: `label_continuity_minimum_switch_gain`, `label_continuity_maximum_loser_ratio`, `label_continuity_check_budget`, `WIDE_CLASS_QUANTA`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: With J links, Q <= J K(K-1)/2 candidates per iteration. Tie-peer lookup is O(Q) after ranking. For a check budget b, charged checks are at most b, including peers. Decoded look-ahead results count as checks only when consumed; reserving their allowance bounds waiting trials at b - 1. Physical trial decodes are therefore at most 2b - 1 for b >= 1 and zero for b = 0. This excludes the baseline decode, winner-direction diagnostics and final verification. Each trial costs O(N (B + J) K^2), so trial work per iteration is O(b N (B + J) K^2), in addition to the cubic gain screen and ranking. Accepted repairs strictly decrease the integer switch total; their number is bounded by that decrease, not by a founder-sized cap.

<a id="pr18"></a>
## pr18 Label continuity verification, row maps, outcome record, winner directions

Verify the accepted row maps preserve class/capability structure and strictly improve the required painted-switch total. Record winner directions and identity status. A repair whose verification fails cannot be accepted solely because its screen looked favourable.

Implementation: [science/painting/label_continuity.py](../../haplotype_reconstruction/science/painting/label_continuity.py), [contracts/panels.py](../../haplotype_reconstruction/contracts/panels.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N B S'^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr19"></a>
## pr19 Painting stage order, product, records and views

The stage orchestrates model fitting, label continuity, decoding and release, in that order. It owns checkpoint progress and cache budgets; science computes models and batch results. Publish typed painting and model diagnostics with declared source identities. When the fine and reference targets differ, publish a second painting at reference_snps_per_bin under painting/reference, bound to the fine painting’s derivation. Apply exactly the fine painting’s label-continuity row maps, then fit the reference resolution’s own copying chain at the same estimated genotype-outlier mass and decode it. Pedigree preparation, map-scale estimation and projections read this reference painting; its per-bin rules retain their reference units. When the targets coincide, both readers use the fine product with no extra decode or publication. Founder refit, family phase, recombination, exports and evaluation use the fine painting; refit does not feed back into pedigree scoring.

Implementation: [contracts/painting.py](../../haplotype_reconstruction/contracts/painting.py), [science/painting/diagnostics.py](../../haplotype_reconstruction/science/painting/diagnostics.py), [stages/painting/tasks.py](../../haplotype_reconstruction/stages/painting/tasks.py), [science/painting/run.py](../../haplotype_reconstruction/science/painting/run.py), [stages/painting/records.py](../../haplotype_reconstruction/stages/painting/records.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Sum of the component estimator/continuity/decode costs, with contig-affine state and validated evidence routes.

<a id="pr20"></a>
## pr20 Pairwise founder sharing (optional report)

For every pair of samples, count the founder rows the two samples' released tracks share, bin by bin: where all four tracks are `SINGLETON_NAMED` ([PR13](#pr13)), the count is the multiset intersection of the two samples' row pairs (0, 1 or 2; a sample whose two tracks name one row shares both copies with another such sample). Rows are component-local and both samples of a pair share the component's bins and panel, so the count needs no row identity across components or label-continuity links. Every other bin of the pair is classified by its worst track, in this order: a track abstains (no evidence or low posterior); a track is unidentified (background, or a class with no called allele); a track names candidate rows (pooled or local allele equivalence, or a switch interval inside the bin: rows identical by state, alias-uncertain). Each bin weighs its length on the working map, M(edge b+1) − M(edge b) in Morgans ([PR02](#pr02) edges; fallback rate off the map), because the identity-by-descent state of a pair changes at a constant rate per Morgan: equal Morgans carry equal information about the relationship, and physical length would overweight low-recombination stretches. With a constant-rate map the shares equal physical-length shares. Sums over components and contigs give genome-wide (included contigs) and per-contig IBD0, IBD1 and IBD2 shares of the jointly named length, with the shares of the painted length that each reason leaves uncounted.

These are identity-by-descent shares relative to the panel's founder rows. Founders that assembly cannot separate are one row, and two samples carrying such a row count as sharing it. Counting only jointly named bins conditions on all four tracks naming a row. A shared founder copy is one haplotype, so where founders that are never named (pooled or background) are common, the named subset slightly over-represents sharing; the coverage columns state how much of the painted length the shares rest on. The report reads published paintings and feeds nothing back; it has no checkpoint record and changes no other product. `[painting] pair_sharing` selects it (off by default; its tables have N(N − 1)/2 rows per scope).

Implementation: [contracts/pair_sharing.py](../../haplotype_reconstruction/contracts/pair_sharing.py), [outputs/reports/pair_sharing.py](../../haplotype_reconstruction/outputs/reports/pair_sharing.py), [results/pair_sharing.py](../../haplotype_reconstruction/results/pair_sharing.py).

Parameters by name: `pair_sharing`. Values, units and current rationale are in the [generated settings reference](../reference/settings.md).

Cost and scope: O(N² B) per contig in NumPy row passes over pairs, O(P + N B) memory with P = N(N − 1)/2 (no N² × B array); output N(N − 1)/2 rows per table and contig.

## Run-level painting calibration

Once all analysed contigs have final assemblies, each contig fits three reference folds with
one third of the selected markers in each reference window hidden per fold. The reference fits
use the same confidence divisor as the painting, the pilot outlier rate, zero allele-misread
rate and the exact evidence leave-one-out law. The confidence divisor is set by the read-state
configuration or selected on the scalar route before the reference folds run. The predictions
from the three folds cover every selected marker.
Each prediction averages the genotype laws of the founder label pairs over their held-out
posterior masses, including the background label for error tracks.

At each observed cell, the joint fit uses the site's prediction for that sample in the retained
branch and the mean prediction of the other samples in the redraw branch. It maximises the
likelihood over one outlier rate per sample and one shared misread rate. Two scaled-logit
L-BFGS-B fits are polished with the analytic arrowhead Newton step. With the misread rate
fixed at the joint estimate, a one-dimensional likelihood fit estimates the common outlier rate
used by painting. The held-out reference models are fitted once at the pilot rates.

The calibration verifies both starts against the projected gradient in rate space. At an active
bound the score may point out of the legal range. The maximum remaining absolute score per
observed cell must be at most 10⁻⁷. The fitter compares the starts with a direct sum of cellwise
log likelihood ratios. It flags a split as unresolved when the shared rate or a sample rate differs
by at least 0.0001 between starts within 10⁻⁶ NLL (or 32 floating-point spacings of the pooled NLL
if larger). A singular shared-rate direction or a best fit that fails the rate-score check also leaves
the split unresolved. A sample with no rate information is individually unresolved. The solution
with the better NLL supplies the working downstream rates, including a common outlier rate
re-estimated at its shared misread rate. If no cells are observed the working rates are the pilot
outlier rate and zero misread. Pedigree exclusion withholds certificates for affected dyads,
and for dyads with a sample likelihood range reaching `exclusion_epsilon_flag`. Each range
contains the rates in [0, 0.5] with `2 × ΔNLL ≤ 2.70554` from the fit at fixed misread and
other sample rates. This nominal likelihood criterion uses the independent-cell model.

For interior rates the 95% sandwich intervals cluster by genomic block within each contig,
summing all libraries' influences within each 100- or 1,000-marker block before squaring.
This allows shared site errors and shared reads within a block. The calculation conditions on
the reference predictions and uses blocks as sampling units. It does not measure systematic
errors in the reference predictions or dependence between blocks. The shared-rate standard
error is unavailable at an active bound. The common-rate standard error is also unavailable
at its bound. The one-sided 95% likelihood-ratio endpoint is the first inward rate with
`2 × ΔNLL = 2.70554`, using the available parameter range if there is no crossing. The profile
for the shared misread rate reoptimises the sample outlier rates at each trial. The common
outlier-rate profile conditions on the fitted misread rate. A physical lower boundary includes
zero. An interior rate’s sandwich uses the active-bound subspace when the other rate
is on a bound. The profile endpoints have nominal coverage under the independent-cell likelihood.
Coverage with shared reads can be far below nominal. With 60 libraries sharing one read outcome
per block over ten independent blocks at true d = 0.01, the round-2 stress case bounds coverage
of the misread interval above by 18.13%.
A globally unresolved split has no sampling intervals or boundary-profile limits. The
record still includes the conditional likelihood ranges for individual libraries.

On the scalar route, each contig evaluates every `divisor_grid` value and
`calibration_folds` fold at the pilot outlier rate, zero allele-misread rate and the exact
evidence leave-one-out law. Fold f hides the f-th of `calibration_folds` contiguous near-equal
parts of every reference window: those selected sites are unobserved for every sample during
fitting and label continuity, and every window keeps the rest of its own sites. The evidence
divisor corrects for dependence among the sites within a window, so it is tested where that
dependence acts: by predicting part of a window from the rest of it (hiding whole windows
scores a window predicted from its neighbours only, and prefers no tempering at all). Component preparation, continuity,
and decoding-grid construction otherwise follow painting. Forward-backward then
returns every ordered emission-label pair's posterior mass, mapping each error track
independently to BACKGROUND. All originally observed hidden sample-site cells contribute
log sum_ij m_ij [(1 - eps) sum_g G(g | p_i, p_j) (K_d L)_g + eps B], where L is normalized,
p is the called allele or background frequency, and G is the independent-allele genotype
law. This is the confidence objective: the held-out log posterior predictive density.
It uses neither a hard decode nor a release threshold or an eligibility filter.

The same fits also give the path objective. The hidden-window component is decoded as
painting decodes it (the label pair of each bin, before any release gate), and every
originally observed hidden cell contributes
log [(1 - eps) sum_g G(g | p_a, p_b) (K_d L)_g + eps B] for the decoded pair (a, b) of its bin:
the model's own site emission at the decoded labels.

The final reduction pools both objectives over all analysed contigs and folds and chooses
two evidence strengths from the one grid, with ties to the smaller divisor in both: the
PATH divisor has the largest path objective, the CONFIDENCE divisor the largest predictive
density. The two answer different questions. A weak divisor lets the decoded path follow
the data closely (sharp switches); a strong divisor keeps the chain's probabilities honest
when panel rows carry errors and sites of a window do not err independently. Both
objectives, cell counts, estimates and per-contig durations are published in
`painting/calibration` and its report (`calibration_divisor.csv`: `log_predictive_density`,
`path_score`, `selected`, `selected_path`).

Painting then fits the copying model twice per component when the two divisors differ. The
path fit (emissions tempered by the path divisor) serves label continuity, decoding,
candidate masks, switch counts and direct support. The confidence fit (the same estimator
on emissions tempered by the confidence divisor) serves the release posteriors qF and qAF
of the decoded labels. Confidence emissions are the path emissions times
(1 + (n_w - 1) r_path) / (1 + (n_w - 1) r_confidence) per sample and reference window: the
site floor is applied before tempering, so no second pass over the evidence is needed. The
published `PaintingTransitions.site_correlation` and the packed emission cache are at the
confidence strength, which family phase reads. The pedigree (preparation and map-scale frames)
reads the painting at the path strength (`science.pedigree.prepare.path_correlation`): its
questions are which painted labels a sample shares with a candidate relative, questions about
the decoded path, and at the confidence strength (up to 128 on crosses without sequenced
parents) the evidence that tells a full sib from a parent is divided away. It uses the packed
cache only when the two strengths are equal and otherwise rebuilds the emissions.
`Painting.emission_divisor` records the confidence divisor and `Painting.path_divisor` the
path divisor. With equal divisors there is one fit and one set of emissions.

The two reference decodes the pedigree reads (the reference painting and the refit repaint)
also carry the label-error statistic h = (u, v_0, v_1) of the released labels
(`ComponentPainting.label_error`; the pedigree's A9, A10 and PD29 allowances). h is read from
the untempered chain, divisor 1 (`science.painting.parameters.LABEL_ERROR_CORRELATION` = 0):
the copying model fitted at r = 0 by the same estimator and the label-pair posterior masses of
that chain over the decoded labels. When the confidence strength is 0, h comes from the release
pass itself; when the path strength is 0, from the path chain; otherwise a third model is fitted
per component and a second forward-backward pass runs over the path emissions rescaled to
r = 0 (with the read state, over read matrices built at weight 1, deferred as the confidence
matrices are). The labels, their release, the packed emissions and the published correlation
stay at the run's two strengths. Held-out read prediction does not use label identity. Without
the read state it chooses both strengths; with the read state both divisors are fixed (below).
With h at the confidence strength,
an independent-site simulation at half depth chose divisor 4 instead of 32, and its label
posterior sharpened on thinner data: mean u fell to 0.3 times its value while the true label
error rose 3.8 times. At r = 0, h rose with the true label error on
every design tested (independent-site, short-read backcross, medium and long reads; depth 5
and 2.5), its top tenth of bins held 5.3 to 9.0 times the mean error, and the independent-site
design's observed/stated error ratio fell from 8.6 / 84 to 4.1 / 7.9. Divisors 4, 8 and 32
each failed one of those checks on some design. h remains a working score: observed label
errors exceeded the stated ones 2.7 to 22 times on those designs, so the pedigree's allowances
keep their floors.

With the read state (`read_classes` > 1) both strengths are fixed (`science/painting/read_calibration.py`) and
no divisor fits run: every analysed contig publishes an empty divisor record. The path divisor is
`path_divisor` (4). The confidence divisor is `confidence_divisor` (8). It tempers the release posteriors,
also those of the repainting the pedigree reads, and family phase's confidence-weighted emissions; the
pedigree's source emissions use the path strength. Until 4.24 it was chosen per run, from
1 to 16, by each sample's held-out log probability of a hidden third of every reference window given
the rest of its data under the read-state chain. On simulations with known truth that criterion chose
too small a divisor on every design with realistic artefacts or foreign reads. On a 10 kb long-read
design it chose 1, where 4 gave a fifth of the genotype errors (85,014 to 17,532) and a seventh of the
switches (51 to 7). Variants that hide whole
windows or single sites chose 1 on every design. These three held-out read-prediction objectives
reward the sharpest painting and failed as selectors for the released calls and phase; on the long-read
design measured, the divisor acted mostly through family phase's two-parent solves. The divisor is
therefore fixed from truth designs, as the path divisor is. The outlier-rate step uses every analysed
contig.

An inferred library whose fitted covariance curve gives zero intermittent loss gets a second check on its own
read depths. At each adjacent spacing from 1 to 5 bp, the sum of squared depth differences divided by the sum
of the two depths estimates one minus called-read overlap. A depth-weighted line estimates its limit at zero
spacing. Four distinct nearby markers spanning at most 10 bp supply a separate moment check on the same
observations. For an inner
depth Y, adjacent depths L and R, and fourth depth F, let V=(Y−L)(Y−R) and T=V(Y−F). The ratio of the sum of
V to the sum of Y estimates the same conditional loss as the paired contrast. The root of q(1+q)=u, for
u=sum(3V+T)/(2 sum Y), estimates the ordinary loss under homogeneous independent thinning. Both inner sites
contribute. Heterogeneous read qualities separate these targets slightly and require u−v−v² ≥ 0 for v=sum V/sum Y.

The paired and four-marker estimates must each exceed zero by the read-sharing detection multiplier times
their uncertainty. The variance condition and the agreement of paired and three-marker estimates must hold
within that multiplier. The loss check borrows this conservative multiplier. The read-sharing family-wise
test count covers sharing detection and library splitting. Each loss contrast uses the larger delete-sample
or delete-1-Mb-block standard error.
The same short-gap endpoints must also show extra sample-specific depth variance under a separable Poisson
model. At each endpoint the check subtracts scaled cross-sample depth products from the within-sample
factorial second moment. The scale uses each sample's whole-contig depth. Cross-sample products remove
common site intensity in expectation under the model. A site shared by two pairs contributes twice.
The check recomputes the scale after each deletion, using the same sample and physical-block uncertainty
rule. Blocks without short pairs still contribute to the whole-contig depth. The excess must exceed zero
by the same multiplier times its uncertainty. Sample-specific effects other than regional intensity can
also contribute to this excess. Sparse or contradictory observations use the covariance fit.
A supported correction sets loss to the measured paired intercept and fits unit nonnegative covering masses on the existing
read-length grid using squared adjacent depth differences at real, depth-weighted gaps. The offset and
allele-evidence chains then consume that library's corrected loss and shape, including the implied covering
depth. The per-library calibration report records the decision, contrasts, support and uncertainty.
The working estimate assumes local continuity of the underlying coverage intensity and a contiguous common
footprint at very short gaps. Independent-site observations and whole-cell dropout can violate those assumptions.

Whether the run uses the read state is decided from the data first (`stages/painting/read_state.py`).
Every analysed contig's read-sharing estimate (evidence stage) is tested, and the samples are grouped
into sequencing libraries by divisive splits tested the same way. All these tests share one
family-wise level: a library shares reads when some lag bin's excess exceeds z* standard errors,
z* = Φ⁻¹(1 − α / M), with α = `sharing_detection_alpha` (1 %) and M every one-sided test the
procedure can make, fixed before any test is read: each contig's lag bins that hold site pairs, once
for the all-sample estimate and four times for each of at most 2^`library_levels` − 1 candidate
splits (the parts' difference in both directions and each part's own estimate). Counting only the
all-sample bins accepts a split of std's chr18 on noise. The count does not correct for the split
being chosen from the same depths: two-means partitions of one library give contrasts above z*, and
the material survival difference (`library_survival_tolerance`) is what rejects them. Samples in
libraries without sharing bypass the read state; when no library of the run shares reads, the whole
run takes `read_classes` = 1 (the calibration above and the paintings the pedigree reads). The
calibration records α, M, z*, the route, each library's largest excess / SE with its signed margin
to z*, winning lag bin and usable bins, and each candidate split's sizes, contrast and margin. The
run log warns when a library's largest excess / SE, or a split's deciding contrast, lies within a
factor of two of z*: the decision is close to the detection edge (a simulated library with
independent reads and regional depth variation reaches z* + 0.005 on one contig).

Mixed-technology painting can have higher genotype error for long-read samples on some chromosomes.
With the earlier decoder, the same 30 ONT samples had 0.05280% genotype error in the 5× ONT/PE150
simulation and 0.00579% in the pure ONT control. Chromosomes 8 and 20 accounted for 87.1% of the mixed ONT
errors in that comparison. On the saved mixed inputs, replay with the destination-aware decoder gave
0.09390% genotype error in fine painting and 0.10685% in the reference repaint for the ONT samples.
The mixed replay released 92 of 98 true Tier B parent edges and had zero false parent edges, including
partial calls.

At clean calls with qAF ≥ 0.999, the saved simulations recorded 623 label errors in `seed`
and 2,012 in `std`, compared with posterior expectations of 78 and 429, respectively.

### Adaptive loss offsets

The depth-only chain infers the number of covering reads lost to deletions or third-base calls at
each evidence site. For positive fitted loss, its pilot width starts from the upper Poisson quantile
(tail probability `loss_pilot_tail`) of stationary lost depth at the library's highest mean covering
depth. The pilot adds `loss_pilot_extra_offsets` for depth jumps and bounds the result to 13–33
offsets by default. All observed depths in the span, including those between selected sites,
condition the pilot. Each site keeps at least `offsets` (three by default) and discards only an
upper tail with pilot posterior mass at most `loss_span_tail` divided by the number of evidence
sites in the span. The union bound limits the discarded path probability within the finite pilot
to `loss_span_tail` (0.0001 by default).

A second forward–backward pass conditions the depth chain on these supports. The site marginals
weight the allele likelihoods and the adjacent joint laws weight the class operators. The builder
uses one joint-law scratch matrix per sample, independent of span length, and computes the retained
site and edge laws in parallel across samples. Zero fitted loss bypasses the pilot because all
posterior mass sits at offset zero. The wider-support checks include observed depth jumps and
high-loss cases and compare both site and edge laws.

The read model uses the fitted overlap for each adjacent pair of evidence sites and averages over read
age within the retained state. Between selected sites it composes the intervening depth-conditioned
operators. This approximation can propagate allele evidence across a span that no single molecule could
cover. With fixed 30 kb reads, one called read at each of three sites, mean covering depth one, zero loss
and a 1% base-error probability, the model gives final REF probability 0.713 after an initial REF at
positions 0, 15 and 30 kb. The molecule reference gives 0.500. The calculation uses the middle site's
depth and skips its allele evidence. At positions 0, 7.5 and 15 kb, the endpoints have positive overlap
and the probabilities are 0.909 and 0.884, respectively.

A zero-overlap span reset would replace the composed operator with the target class law when consecutive
selected sites skip an evidence site and their separation reaches the longest positively weighted length
in the library's fitted distribution. The fine painting had zero such spans across famhs, longbc, seed,
bc8, std and TroMau. The six paired reset replays agreed with their controls on released genotypes and
switches.

Libraries whose fitted overlap exceeds one half at the median evidence gap use an exponential
carry law. The carry in base pairs minimizes the inverse-variance weighted residuals of the bin-averaged
exponential against the read-sharing curve, keeping the fitted zero-lag loss. Its survival composes over the
evidence grid and any selected-site subset. Short-read libraries continue to use the fitted overlap law.

### Foreign-read class and bin operators

`[painting] foreign_read_share` is a fraction of reads estimated by default. A declared value in
`[0, 1)` fixes the fraction. One foreign read retains its donor label, including BACKGROUND, while it spans sites.
The Poisson mean foreign depth is
$m=2\,\mathrm{share}\,\mathrm{covering}$, where covering is per homologue. At a selected-site gap with fitted
survival $\phi$, the probability of no foreign arrival is $q=\exp[-m(1-\phi)]$. An own read state follows its
depth-conditioned transition with probability $q$. A departing foreign state restarts at the site's own class
law with probability $(1-\phi)q$. Entry and renewal use the same donor probabilities for a recipient and site.
The donor label is drawn from the leave-one-out cohort label law
$w_{-n}(k)=\bigl(\sum_j z_j(k)-z_n(k)\bigr)/(N-1)$, where $z_j(k)$ is sample $j$'s mean homologue occupancy of
label $k$ (BACKGROUND included) in the same emission-label pair posterior that the redraw law is projected from. Its
allele marginal $\sum_k w_{-n}(k)A_{tk}$ is therefore the redraw law's leave-one-out cohort ALT frequency
$(1+q_2-q_0)/2$ at every site: one law serves the redraw and the foreign class. The law is constant on a segment,
the run of sites whose genotype law comes from one posterior of one bin: in the calibration and the paintings that
read the reference law, the part of a reference window one held-out fold predicts; in a post-painting consumer, the
painting's decoding bin. A donor already present keeps its label across a segment boundary; only new arrivals use
the new segment's law. The calibration occupancies are stored in the assembly panel's label order, with
each fold's label-continuity relabelling undone per atomic span. Paintings read them in their active label order.
If refit changes a selected inference allele and the foreign class is active, repaint recalculates the held-out
predictions on the refitted panels at the original reference-fit settings. Both the redraw and the donor
probabilities then come from the same posterior on the refitted alleles, including when classes merge or split.
P9, the short-read site pass and the paintings read the reference predictions. Pedigree source and child scoring,
map frames and family phase read their painting's own law.
The single-occupant chain approximates the Poisson foreign depth.
At 5× total depth and 1% foreign share, the chain's stationary occupancy at a short gap is 0.0476 versus 0.0488
under the Poisson law.

The genotype likelihood anchors the foreign factor. A donor with a carried named label shares that physical
founder allele, including at an unresolved site, so its factor is exactly the own factor in P9 and the own-law
marginal in painting and pedigree. The BACKGROUND donor and any non-carried named donor draw an independent allele.
The observation misread probability acts on every molecule before base error, and the same raw cohort redraw
likelihood enters both the numerator and denominator. A mirror pair swaps the own homologue classes and keeps
the donor coordinates fixed. Unobserved sites have unit factors.

Heterozygous allele configurations use a donor-neutral factor. This approximation prevents the foreign class from
substituting for errors in the lumped read-state classes. Without this rule the foreign class stood in for the own read state wherever that state is an
approximation: the lumped 'balanced' read class redraws its split at every site, so a long-read sample with a
persistent uneven split (for example two reads on one homologue and six on the other across a window) was
under-predicted at every heterozygous site, and a donor read from a label locally identical to one of the pair's
labels acted as one more persistent own read. Its benefit grows with the number of covered heterozygous sites, so
it outweighed even a share of $10^{-15}$ and results jumped as the share approached zero. On famhs_d chr18 (fold 0,
held-out score over share 0) the untempered gain was +555 nats at $10^{-15}$ and +2,746 at $10^{-7}$, almost all in
sample-windows whose hidden heterozygous sites fall in the balanced class with an uneven split and none in windows
the exact classes cover; with nine classes, where those splits are exact, it was 0 and +141. With the rule it is
-0.1 and +53 at five classes. Pooled over the calibration material, a share of $10^{-7}$ moved the divisor
criterion's margin by about 580 nats instead of 21,876. A foreign read from a different haplotype still carries
alleles the sample's genotype lacks wherever the haplotypes differ, so genuine contamination keeps its evidence.

The libraries that QC A corrected ([Contamination](#contamination)) carry no uniform foreign class: $m=0$ for
them, and their foreign columns form no donor ratio, in the repaint and in every later consumer of the corrected
likelihoods (the pedigree's source and child chains and map-scale frames, family phase). With no entry and no
arrival those classes are unreachable, so their factor is free: it is zero at the row's observed sites in the site
tape and in the pedigree's within-bin BACKGROUND chain, which leaves their backward messages only the own classes'
restart. With GL-anchored donor ratios the unreachable classes dominated the max-normalised backward messages on
long reads and underflowed the own classes to zero; with a unit factor they still set the normalisation, the own
classes' maximum falling to $2.6\times10^{-22}$ of it. The child chains' read terms keep a unit factor: their
products carry no gauge shared across classes. Their corrected likelihood is already a fitted foreign-read model, with
its own $\alpha$ (0.010 to 0.24 on TroMau) and a population or donor law $q$. The anchor above assumes the
uncontaminated binomial read law, so the class would explain the contaminant's reads a second time: at a
contaminated site its column grows by about $(1-\alpha)+\alpha q/e$, up to about 200 for $\alpha\approx 0.2$. On
TroMau (six corrected libraries, estimated share $1.2\times10^{-4}$) the double count moved the repaint's label
model on all 22 contigs and fragmented the corrected libraries' paintings; the pedigree lost two parent pairs and
released one edge whose margin came from a corrected competitor. Without the class for those rows the two parent
pairs return, the artifact edge goes, and the repaint's label models return to 4.22's (exactly on 8 of 22 contigs,
within a grid step on the rest). The uniform class at the run share is a nested, much smaller component of the same
mixture, so one model per row avoids the double count. A corrected row's read state is then the own classes alone,
as at zero share; other rows are unchanged. The correction is site by site, so it does not model a long contaminant
read that spans many sites. On a known-truth long-read simulation with five corrected libraries (2-30 %
contaminated) and a true share of 3e-3, the corrected libraries gained phased heterozygotes (1.38 M to 2.13 M) and
lost genotype errors (1.148 M to 0.777 M) against the double count, but their switch errors rose (189 to 535, long
switches 25 to 100); the pedigree gained one true edge and the other 55 samples were unchanged.

A bin represents the ordered product of these site operators. Each uses a small own block and a foreign update
from persistence, weighted arrivals and a restart on departure. The forward row action walks the sites in order
and the adjoint walks them in reverse. Each action takes $O(C^2+X)$ work per site for $C$ own classes and $X$
donor labels and returns a separate log gauge. All strengths and painting grids use the same site operator.
At zero share the site table has no foreign rows or arrival terms. The fixed-width own-class bin products are
compiled for copying fits, forward–backward and Viterbi. Positive-share builds use the site walk and can project
its fixed-width own-to-own block for consumers that need it. The extended action takes $O(C^2+X)$ per site and
pair and remains cubic over all label pairs. Samples that bypass the read state use the scalar likelihood,
including their held-out count scores.

Calibration replaces each hidden site's GL ratio with its normalized ALT-count probability at the observed depth.
The own classes use their depth-conditioned count laws. A foreign class averages over which read is replaced
by a donor base and over the library loss probability. The cohort outlier term uses the own-class average.
The hidden sites have weight one. The visible and visible-plus-hidden bin actions share the visible D5P
correction; the two actions are contracted between the visible-data forward and backward messages.


### Estimating the foreign-read share

After the joint observation fit, the automatic calibration samples up to 48 evenly spaced reference-window starts
per contig. Short-read libraries score one reference window. Libraries using exponential survival score three
consecutive reference windows by default (`share_long_read_windows`). Each scored span has `share_flank_windows`
reference windows on either side, truncated at the ends of its panel. P9 uses the weight-one read likelihood,
the jointly fitted outlier rate and allele-misread rate, and the leave-one-out reference law from calibration.
Each foreign column carries the long-read own class.

The ordered copy pair starts uniform at the first site of the extended window. Each track jumps independently
at `initial_switch_rate` on the working map. The left flank propagates the whole state into the scored span.
The right flank supplies a backward message averaged over fresh foreign occupancy to condition the copy pair
and the own read class. Flanks use the candidate share being scored.

With $\alpha$ the left forward state and $\beta$ the right message, the score is

$$\log(\alpha\, M_w(s)\, \beta) - \log(\alpha\, B_w(s)\, \beta).$$

$B_w(s)$ starts from the same carried state and takes the same transitions with unit site factors. The foreign
transition conserves mass and the right message is constant across foreign states. Summing over those states
before the blank transition therefore gives the exact blank score. A sample contributes when it has a called
site in the scored span and the read state applies to its library over the extended window.

In the exponential-carry regime, an independent donor replaces one uniformly chosen called base of a homozygote.
With depth $n$ and ALT count $a$, the likelihood of the remaining counts is the original covering-class
likelihood times $(n-a)/(n\,p_{\rm REF})$ for a REF call removed or $a/(n\,p_{\rm ALT})$ for ALT.
This retains the original class law. Heterozygous configurations currently use the own likelihood
in each donor column. A carried named donor also uses the own likelihood.

In the exponential-carry regime, each site's forward or backward action costs $O(X^2 C (C + X))$ per sample and share for
$X$ labels and $C$ own classes: every ordered pair transports the own class of every foreign column.
That is the order of the fixed-pair block, over about five times the sites, with both flanks
recomputed at every evaluated share. Each pair's factors come from per-site tables that do not
depend on the pair, so memory stays $O(X^2 C X)$ per sample.

Each contig evaluates shares 0, 0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01 and 0.03
and one midpoint inside each interval. The gather sums scores by sample before pooling them.
It refines the pooled grid maximum by golden-section search on the piecewise quadratic through
the neighbouring evaluated knots and midpoints. Interpolation uses log share on positive intervals
and linear share at zero. Calibration reports sample-ordered empirical-Bayes medians from a point mass at
zero and a lognormal prior. These use shape-preserving cubic interpolation through the evaluated knots and
midpoints. Unsupported samples carry a support flag. Grid-top samples are reported as lower bounds.
The operational share maximises the pooled likelihood of supported uncensored libraries. Those libraries
receive that share, and all other libraries receive zero. The all-row profile remains available for diagnostics.
QC A corrections continue to suppress the foreign class in downstream consumers.
Shares are fractions of called reads. The simulator assigns foreign reads before mapping and evidence filtering.

#### Systematic site errors in short-read libraries

The one-window survival-law regime models the called reads in a homozygous cell as independent.
Each read is foreign with probability $f_n$. Let $q_l$ be the probability of a foreign wrong call,
obtained by averaging the painting's donor-label law at that site and applying the allele misread channel.
At a retained homozygous configuration, the wrong-read count is binomial at observed depth with probability

$$p_{nl} = (1-f_n)(e_{0,n}+s_l) + f_n q_l.$$

The increment $s_l$ applies to its selected homozygous direction. The cell can contain any number of foreign
reads. P9 multiplies the retained homozygous count term by the ratio of the new binomial likelihood to the
evidence-error binomial likelihood. The binomial coefficient cancels. The own covering-class transport,
ordered genotype misread and heterozygous count terms remain in the likelihood. The raw cohort redraw uses
the evidence genotype likelihood and cohort frequencies as a separate scalar at every share and site rate.

To fit the directional slab, the reference-grid decode supplies named homozygous paths. The cell likelihood
uses the previous round's shares, own-error intercepts and flanking site rates. Libraries need a fitted short
survival law and P9 window support. Founder-excluded, builder-corrected and grid-top censored rows do not train
the slab. QC A follows calibration and uses the first paint. The slab fit uses the founder eligibility
decision available at calibration. With zero allele misread and a positive raw redraw over the observed window, the binomial
term for a called named homozygote is independent of the covering class. The same flank mass multiplies the raw
redraw and retained count terms, so it cancels from the held-path site and count fit. With allele misread or
without this support guarantee, the fit contracts the full covering-class messages.

The contig EM estimates prevalence and directional slab masses. The directions have equal prior odds.
A contig must clear the likelihood gain threshold and a site must have a strict directional posterior
majority. Its correction is the conditional mean rate.

With the new central site rates fixed, the held-path count step jointly maximises the conditional
likelihood of own error and foreign share for each sample across contigs. It uses the same binomial factors
and donor law as P9. The bounds on the own-error intercept are `share_site_error_e0_floor` and
`share_site_error_e0_ceiling`. The count share uses P9's grid endpoints as bounds. The count fit compares
two starts on opposite sides of 0.6% share. The second starts at low error. The highest likelihood
must satisfy the box-constrained gradient check. A supported censored row can receive a count fit. A short-read
row without count exposure retains the evidence error of its contig. The fitted intercept goes into the next
P9 score, which profiles the share over all ordered label pairs. The held-path count share and the
held-out P9 share maximise different likelihoods.

The run starts with ordinary P9 maximum-likelihood shares and the evidence intercepts. It converges
when a full round selects the same sites as the previous round, moves the pooled and every sample-wise P9 share by
less than `share_site_error_jackknife_fraction` (default 1%) of its current delete-one-contig jackknife standard error,
each sample's floored at the pooled one, and moves no sample onto or off the grid ceiling (a censored share leaves
the site fit's training set). The floor is a pragmatic tolerance for degenerate jackknife fits, whose
deleted-contig replicates all agree; with one analysed contig every standard error is zero and the shares must be
unchanged. The test certifies the shares, the site membership and the training set only: the selected rates and own
errors can still move slightly, and a posterior near the selection threshold could cross it in a further round. The
first update is measured against ordinary P9.
Once at most 10% of the samples (at least one) remain unsettled, the next round is sparse: every site and count is
refitted, but P9 rescores only the unsettled samples and keeps the others' last rows. This rests on a heuristic, not a
bound: a sample whose last update fell below its tolerance is expected to move little at the next site state, but a
carried sample can move by more. A carried sample that needs a new P9 knot is rescored over its whole profile, so no
profile mixes two fits. Before any full round follows a sparse round, whatever the reason, every carried sample is
rescored at the sparse round's sites, and a rescored round always hands over to a full round. Each full round's site
fit therefore enters with fresh shares for every sample, and only a full round can converge. Sparse rounds change the
trajectory, not the stopping test: on the five saved short-read replays they reached the plain iteration's pooled
shares, selected sites and censoring states, with per-sample shares within 4e-11, but a run with sites near the
selection or censoring thresholds could end on a different fixed point. At most 20 sparse rounds run, and only while a full round remains under `share_site_error_rounds`, which
caps the full rounds.
Hard site selection can also make the iteration cycle: a site's own correction can move a share enough to drop the
site, and the share then moves back and readmits it. The realistic TroMau simulation alternated between two selections
for 27 rounds; from the second lap on, its shares recurred exactly, its selected rates to 1.5e-12 and its own errors to
1.1e-13. A round recurs an earlier one when every input the next round reads agrees to floating-point precision
(relative 1e-9, absolute 1e-12): the selected sites, the censoring states, the shares, the selected rates and the own
errors. A recurrence at a lag of two to four rounds asks for twice-the-lag full rounds, when they fit under
`share_site_error_rounds`; otherwise the suspicion leaves the schedule unchanged. A cycle of period p is declared when the last
2p rounds are full and each of the last p recurs the round p before it, so that two laps read the same inputs. The run
then stops, logs a warning with the period, and publishes that round, which is one state of the cycle. This is an
observed recurrence within the stated precision, not a proof that the fit has no fixed point.
The site fit uses each sample's current share. Intermediate P9 passes expand around the pooled, sample and delete-contig
peaks. They evaluate all coarse knots to identify the same peak as the full-grid refiner, then evaluate
the adjacent midpoints needed for refinement. Flat or tied adjacent coarse candidates can require all
knots. The terminal pass evaluates the full grid. A contig worker can retain the fixed, evidence-anchored read-class
operators up to a 2 GiB bound. It evaluates every requested likelihood at the current fitted error and site
rates. Larger working sets and evicted states rebuild the operators. If the run reaches
`share_site_error_rounds` (default ten) full rounds before the stopping test passes or a cycle is detected, it logs a
warning and publishes the last completed round.

The run-level share record stores selected positions, directions (0 for REF to ALT, 2 for ALT to REF),
rates, directional posterior probabilities, contig slab fits, the per-sample count fits, the cycle period (0 without
a cycle) and round diagnostics, including each round's shares and whether each share update met the tolerance.
Long-regime profiles are carried through from the ordinary P9 fit. Repainting and family phase use their
own observation models.

### Read-state tempering

Each site's read factor is raised to the bin weight $w$, the inverse design effect. The first D5P pass uses a
backward action to compute the untempered row sums $u_b=M_b(1)\mathbf 1$. The second carries a normalized class
law $\alpha_b$ for each label pair across bins. It starts at the first bin's entry site, with foreign occupancy
$1-\exp(-m)$ spread over the donor labels by the donor law. At each bin the tempered action gives $y=\alpha_b M_b(w)$.
The log correction $w\log(\alpha_b u_b)-\log(\sum y)$ adjusts the bin likelihood and $y/\sum y$ is the next law.
At unit weight the correction is zero in exact arithmetic. The first pass runs over independent sample and bin
chunks. The second pass runs over independent sample and label pairs, in bin order for each pair.

The pedigree source chain and map frames receive the own-to-own projection after the extended correction.
It retains foreign excursions within a bin. The phase likelihood uses the own classes. In divisor
calibration the visible shift enters both block contractions, with weight
one on the hidden sites.

The baseline on the nine truth designs is the D5 build, whose pedigree source chain already used the correction.
The updated model removed a quarter to a third of long-read genotype errors (famhs 2.5x went from 1.92 M to 1.43 M,
and famhs 5x from 210 k to 147 k). At 2.5x the painted switches fell 38 % and the phase switches fell 30 %.
Zero_stress (short paired-end reads, per-sample depth heterogeneity) had 16 % fewer phase switches, 9 % fewer founder
allele errors and 11 % more genotype errors. Its calibration choice moved from divisor 2 to divisor 4. For divisors
8 and 16 the criterion differences from the best were −397,079 and −1,230,531 nats without the correction, and
−6,083 and −17,080 nats with it. At a fixed divisor the genotype errors rose 22 %, almost all true homozygous ALT
cells called heterozygous; without the design's heterozygote ALT bias the rise was 2.5 %. That bias was simulated by
turning reference-homologue reads into ALT reads at heterozygous sites only, which the read-state class model (one
symmetric read error) does not represent. Under the simulator's physical reference mapping loss (the realistic
presets), the corrected model changed genotype errors by +0.07 % (short-read f3) and +0.18 % (a TroMau-like short-read
design) under their own calibration (+0.15 % and +0.51 % at a fixed divisor of 4), with fewer long phase switches
and set-aligned errors, and removed 31 % of the genotype errors of the realistic long-read design; Tier B edges were
identical in all of them. The bc8, hsrand and std results stayed close to the D5 baseline. All released Tier B
edges matched truth. Famhs 2.5x went from 94 to 93 of 98 true edges. The release withheld G0_B → F1_2 when its
bootstrap fraction fell from 0.709 to 0.671, crossing the 0.70 cutoff. The true pair remained the local winner and
leave-one-block-out passed with 14 of 15 replicates. The prototype that corrected only the visible matrices also
withheld the edge at confidence divisor 1, establishing the correction as the trigger.

Single-value grids skip their corresponding calibration fits. The setting
divisor_grid=(10.9,) and both bin sizes 100 gives r=0.1 for both
strengths and reproduces the 4.19 painting.
Every fine and reference painting depends on the final run calibration identity and
uses the same estimates; the reference painting has its own copying-chain fit after
the fine painting's label-continuity outcome. After the founder refit, the reference
decode is repeated on the refit's founders with the same parameters, calibration,
evidence and map, and with the fine painting's label-continuity outcome passed without
row maps (the refit's panels already carry them): painting/refit_reference. Pedigree
consumes that second reference painting; founder refit, phase, recombination, export
and evaluation consume fine paintings.

## Contamination

A library contaminated with foreign DNA carries reads that do not come from its own genotype. Painting measures this
per library and corrects the likelihoods that the repaint, the pedigree and family phase read (4.22; stages
`contamination_cells` per contig and `contamination` for the run, `stages/painting/contamination.py`; science in
`science/painting/contamination.py`). The founder refit keeps the uncorrected evidence: on known-truth runs
contamination left the founders unchanged and damaged only the painting the pedigree reads and the pedigree.

**Model.** At a site with d reads, k of them ALT, a library with own genotype g and foreign read fraction alpha has

    P(k | d, g, alpha) = Bin(k; d, (1 - alpha) theta(g) + alpha q),   theta(g) = (e, h, 1 - e),

with h the evidence read model's heterozygote ALT mean and e the library's own read error, estimated jointly with alpha
(the read model absorbs contamination as error). The own genotype g is the library's painted genotype: in a cross,
genotypes follow the founder mosaic, and a Hardy-Weinberg own-genotype prior absorbed that misfit as alpha. Two
foreign laws give q:

- population: the other libraries' mean ALT read fraction at the site (a plug-in for an unknown source);
- donor: phi(g_D) = (e_D, 1/2, 1 - e_D) at the painted genotype of one sequenced library D.

**Estimation.** Sufficient statistics per contig: each library's read sums over (painted genotype, binned q) cells
and every ordered pair's sums over (painted genotype, donor painted genotype) cells; the run sums them over the
analysed contigs. Construct each contig's read sums, painted genotypes and fitted heterozygote means in its canonical
search coding before pooling. Alpha and e are profiled on fixed grids with a golden-section refinement of alpha.

**Flag.** A library is corrected when alpha exceeds the cohort's median alpha (its clean level) by at least
`CONTAMINATION_ALPHA_FLOOR` (0.008) and the robust z of alpha over the cohort >= `CONTAMINATION_Z_FLOOR` (4). Both are
needed: clean libraries carry a misfit floor (alpha 0.004-0.009 on known truth, highest in a systematic subgroup, the
F1s of TroMau-like crosses), so a robust z alone flags clean libraries and a fixed floor alone ignores a noisier
cohort. The floor is on the excess over the median because the clean level moves with the data: under the realistic
simulator's artefacts a clean half-sib cohort sat at alpha 0.010-0.017, where a fixed 0.01 floor let its founders
(0.020) be flagged. The excess of 0.008 is the earlier fixed floor of 0.01 at the clean level of the runs it was
validated on (median alpha 0.0014-0.0018); on their saved reports and TroMau's it changes no other decision. On five known-truth runs the rule flagged none of about
560 clean libraries and 14 of 15 contaminated ones (the miss: a realized share near 1 %, which changed no call).

**Donor.** For a corrected library the best sequenced donor is the largest donor-law likelihood-ratio statistic on
the pair's shared painted sites (log likelihoods over different site sets are not comparable). It is named only when
its same-homozygote residual, (minor-read fraction where library and donor are the same homozygote minus the clean
libraries' fraction) / alpha_D, is at most `CONTAMINATION_DONOR_RESIDUAL` (0.04): a true donor adds no foreign reads
there (0.001-0.016 on known truth), a relative standing in for an unsequenced source does (0.079-0.213). A stand-in's
donor law lost pedigree edges, so without a named donor the population law corrects (partially).

**Correction.** The corrected library's likelihood rows are rebuilt from its counts under the model above (binomial own
reads: the read model's heterozygote overdispersion is not carried for corrected libraries); unflagged libraries keep
their rows exactly. Compute corrections in canonical search coding and return the likelihoods in input coding.

An assigned donor supplies its painted genotype where both alleles are called. If a track abstains, an allele is
uncalled, or the site falls outside the painting, average the donor's genotype-specific ALT-read probabilities under
its genotype posterior. The posterior combines the Hardy–Weinberg prior at the leave-one-out allele frequency with
$(1-\epsilon)(K_d L_D)(g) + \epsilon(q \cdot L_D)$, using the checked painting's $d$ and $\epsilon$ and the evidence's
stored cohort genotype frequencies $q$ in the same coding. At $d=0$ the cohort redraw still contributes to this
fallback. The recipient's corrected GLs remain raw for downstream observation scoring.

When any library of the run is flagged, consumers read a dense projection of every contig's
likelihoods (the flags are run-wide); otherwise their evidence path is unchanged.

**Tiers** (`quality/contamination.csv`): clean; corrected; interpret_with_care when the correction's alpha exceeds
`CONTAMINATION_CARE_ALPHA` (0.05).

**Known limits.**
- The population law is only a partial correction for one unsequenced donor, and its alpha can be a lower bound:
  when no donor is named the fit can absorb foreign reads into the library's own error up to its grid top (a 20 %
  library read 0.037). Such a library is marked interpret_with_care (`alpha_lower_bound` in the table).
- The painting's per-library outlier rates come from the run calibration, before the correction (a known-truth check
  with the uncorrected rates still recovered every lost edge).
- Only genotype likelihoods are corrected: the read-state class likelihoods (painting and repaint, the pedigree's
  source chain, map-scale frames, family phase's read matrices) still read the raw counts. Validated with the read
  state on for short reads, not for long reads. The corrected libraries carry no uniform foreign-read class
  ([Foreign-read class](#foreign-read-class-and-bin-operators)): its donor ratios assume uncorrected likelihoods.
- The empirical null assumes most libraries are clean: with 45 % of a synthetic cohort contaminated 23 of 135 were
  missed, with 60 % all were.
- The known-truth checks ran at about 10x; a clean control at 1-5x (older simulator) flagged no library.
