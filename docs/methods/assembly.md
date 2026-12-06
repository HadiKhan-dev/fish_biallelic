# Assembly and founder release

Assembly joins local panels into component paths, compares founder counts and releases conservative allele/identity claims. Its bounded seed, join and continuation searches are distinct from proof of a global optimum. N is evidence samples, S the selected scoring samples, L sites, B blocks, K founder rows, R prepared rows and Q unordered founder-pair states. Context and final assemblies have different stopping roles. Search-dependent costs include natural-domain count refits and repeated count rounds; a complete pass is not guaranteed cubic.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="u01"></a>
## u01 Assembly evidence view (neutralised founder evidence, float64/float32 copies, depth keys, float64 release)

Construct neutral founder-visible evidence in float64 and the declared scoring view in float32, preserving positions, observation masks and exact depth-content keys. Decoding into shared storage and copying a supplied evidence record must agree. Release the larger neutral view only at its declared lifetime boundary.

When every discovery site is kept and no founder sample is excluded, the evidence contract already makes every unobserved raw GL triple exactly 1/3. For dense raw inputs the contig adapter borrows read-only GL and observation views in this case, and owns only the float32 scoring copy. Coded inputs expand directly to the active consumer's neutral, scoring and observation arrays. Other inputs use the original masking/copy route; generic likelihood callers keep that route by default. A consumer's release of its neutral field cannot invalidate another view or the raw evidence.

The application chain caches count-free raw/founder evidence and exact depth keys. It hashes identity-checked count windows in bounded sample batches, discarding each decoded batch after use. An `AssemblyEvidenceSource` carries only immutable inputs and keys through selection; the assembly consumer constructs its own view on demand. Scoring and masked-neutral arrays are not kept in the chain cache between consumers. The paired evidence-v2 checkpoint reconstructs coded counts and masks from its GL pair table/code stream; only fallback rows retain those dense fields. Exact reconstructed count rows and founder-mask rows enter the depth-key hash in canonical little-endian order.

<a id="read-sharing"></a>
**Read sharing.** The neutral view is the centred view itself; the scoring view carries one correction. The objectives that read the scoring view (the joins' binned emissions, the count step, founder refinement with its proposals and guard, the diplotype and site exchanges) score a sample's sites as independent observations. Reads span sites, and what neighbouring sites share is which homologue their reads sampled: a heterozygote covered by one homologue's reads looks homozygous at every site of the stretch, and site by site it is charged the heterozygote's penalty again at each. The scoring view removes the repeated part. Call a sample's *objective sites* the kept sites with a called row of the role's selected panels at which its likelihoods are informative. At an objective site j that looks homozygous (max(L(0), L(2)) > L(1)), when the sample's previous informative site also looked homozygous,

    log L'(1) = log L(1) + phi_j (log max(L(0), L(2)) - log L(1)),

where phi_j is the *stay probability* of the sample's single-homologue read classes under its library's fitted three-class [read chain](painting.md) (reads of both homologues, of homologue 1 only, of homologue 2 only). For a single-homologue class h, s_h is the probability that the class persists from the sample's previous objective site to j (the diagonal entry of the chain's operators composed over the sites between); phi_j is the mean of s_1 and s_2, clipped to [0, 1]. Only the heterozygote of the raw triple moves: L(0) and L(2) are unchanged there, and the corrected triple is then centred as every other cell on its own cohort likelihood (with the outlier mixture and the allele misread), so in the centred view the homozygote values of a corrected cell fall where its heterozygote rises; the floor and the predictive codes of pairs with unknown alleles read those centred values.

Two memories run along a sample, over the whole contig. phi restarts at each of the sample's objective sites and composes the chain over every site in between. The condition on the previous site is the look of the sample's previous informative kept cell, whether or not an objective reads that site: after a cell that showed both alleles a homozygous look is charged in full once (the reads were sampling both homologues, so the look is a change of read class and evidence against a heterozygous pair), and a homozygous-looking kept cell that no objective reads lets the next objective site be corrected. phi is 0 at a sample's first objective site and for a sample that bypasses the read state (deep at every site): their cells stay the uncorrected ones bit for bit. It is not 0 where no read is shared: a class then persists only by chance, and s_h is the site's class law of h (the chance that fresh reads again cover one homologue, one half at depth 1). A library without detected read sharing takes the same chain at survival zero and is corrected by that mass. The rule exchanges with REF and ALT, reads no panel and adds no declared constant.

What it replaces and why. Without the correction the join and the refinement's proposal surrogate need the cost of a change multiplied by the shared path divisor (4), which stands for this dependence. On known truth (71 simulated contigs of ten designs, the best path on the true panel under the refinement objective), the sample-sites given a wrong founder pair fell on long reads from 5.2 % (divisor 4, no correction) to 0.59 % with the correction at the copying model's own cost (the exact read-state kernel: 0.27 to 0.49 %), on short reads from 0.061 % to 0.048 %, and on the clean control from 0.084 % to 0.053 %, where the correction with divisor 4 was worse than without (lab435, agents/d2_objective). No planted tail exchange, merge or drop of founder rows was preferred on the corrected evidence. A second form was tried in its place: the shared-read fraction the chain implies, q_h = 2 s_h^(1/n) - 1 at the implied depth n = -log2 law_j(h) (n reads each kept or drawn afresh from either homologue persist with probability ((1 + q) / 2)^n), which is zero without shared reads. It reaches nearly the same paths on the true panel (0.70 % on long reads, 0.047 % on short reads, 0.055 % on the clean control), but in whole-pipeline runs it made a wrong link or lost a founder row at junctions with few carriers on each of three clean long-read seeds, where the stay probability did not (lab435); the stay probability was kept. Neither form has a measured margin at those junctions: the outcome there follows the search's trajectory. Its known weakness is the one the second form removes: it is not zero without shared reads and it falls with depth at a fixed shared fraction, so part of what it does is a depth-dependent discount of independent evidence. What the correction misses against the read-state kernel: persistence is charged only where a pair's two founders differ, so the edges of homozygous-by-descent segments are located less sharply. The floor of the centred site term is still needed.

The strength follows the view, per role and contig. The view carries the correction when at least one of its cells differs from the centred view; its joins and its refinement surrogate then charge the copying cost alone (`ASSEMBLY_PATH_DIVISOR`, 1). Where no cell differs the scoring view is the centred view bit for bit and both keep the shared path divisor, because the cost alone on uncorrected evidence failed on known truth: that is the case with `[assembly] read_classes = 1`, and for a contig all of whose samples bypass the read state. One function decides it from the view (`science.assembly.parameters.path_strength`); the join's settings and the refinement's carry the view's flag, and their identities bind it. The view is corrected per sample: one sample with a corrected cell makes the strength the cost alone for the whole contig, and the samples deep at every site then read the uncorrected evidence at that strength. A library without read sharing is corrected by the chance mass above and read at the cost alone; neither the known-truth check nor the whole-pipeline comparisons covered such a library: every library of every design, the short-read ones included, shares reads.

Not corrected: the neutral view (level planning and the linker read it: the linker's model was not tested on the corrected view); discovery and local selection (there the correction removes true homozygotes' evidence); the tail exchange (it carries the exact read state) and the painting. The chain is the one the tail exchange opens ([founder refinement](founder_refinement.md#tail-exchange)): the painting's read-state builder fitted from the evidence records with the run's detection threshold, own classes only, always three classes here. Its identity (the read-state settings, every analysed contig's evidence identity and the observation product) is bound into every assembly role's identity. The corrected cells pass through an exponential and a logarithm, so the last bits of the scoring view, and with them the identity of a join (which binds the digest of its evidence), can differ between node types with different mathematical libraries: a level resumed on another node type then computes its joins again instead of reusing them, a cost and never a different kind of result.

Implementation: [science/assembly/evidence.py](../../haplotype_reconstruction/science/assembly/evidence.py), [stages/assembly/read_memory.py](../../haplotype_reconstruction/stages/assembly/read_memory.py), [science/painting/read_inputs.py](../../haplotype_reconstruction/science/painting/read_inputs.py) (`site_operators`).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). By name: `read_classes`, `ASSEMBLY_PATH_DIVISOR`, `PATH_DIVISOR`.

Cost and scope: O(N L), plus one pass of the read chain's depth operators over the contig per role (O(N L) with the chain's offset width squared). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="u02"></a>
## u02 Roles, identity binding, level loop, stop rule and refinement hand-off

Complete panels, initialise one component per block, then run hierarchy levels. Evaluate stop reasons on the unrefined hierarchy output in precedence order: single component, no count reduction after the initial level, requested context depth, then final minimum-depth/all-breaks condition. Final-role refinement follows every level and never increases K; its count rounds only remove founders. Carry refined and unrefined first-level context to later refinement.

Implementation: [science/assembly/run.py](../../haplotype_reconstruction/science/assembly/run.py) (stop rules and context transitions) and [stages/assembly/final.py](../../haplotype_reconstruction/stages/assembly/final.py) (level orchestration for final and context roles).

Parameters by name: `minimum_levels`, `batch_size`, `min_boundary_informative_samples`, `selection`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(levels). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="u03"></a>
<a id="prepared-panels"></a>
## u03 Prepared panels: local selection's panels, read at the release level without the supporter rule

Assembly starts from each block's local panel. Local selection releases an allele when its posterior reaches the
release level (`min_call_probability`) and enough carriers support it (`min_supporters`, or a context witness).
`inference`, what every likelihood of assembly and founder refinement and the count rule's row geometry read, is the
posterior local selection stored for the allele, read at the same level with the supporter rule left out: ALT when
P(ALT) reaches the level, REF when P(REF) does, unknown otherwise and at every not-kept site. A posterior exactly at
the level is a call, and the rule is the same with REF and ALT exchanged. The level is the release's own setting,
passed to assembly; assembly declares none. For a row that local selection merged from tied alternative panels the
stored posterior is the least confident alternative's ([tie consensus](selection.md#ls24)), so the reading calls its
allele only where every alternative's posterior reaches the level on the same side.

`released` stays local selection's calls, supporter rule included. They are what is published and what every stage
after assembly reads: the painting, the context refit, the [founder refit](refit.md), the pedigree and the phase work
from the released calls of the prepared rows the final assembly linked. A row that assembly itself appends keeps the
two apart in the same way: a diplotype-exchange row's reading is built from the reading of its three rows and its
released calls by the same rule from their released calls, and a splice row copies each field of its two rows. An allele local selection left unreleased
stays unreleased there; the founder refit fills it later from the painted carriers when its posterior reaches the
[error budget of a released call](release.md). The record keeps its key, `completion`, the seam at which a final or
context assembly starts and resumes.

The supporter rule is not applied in what assembly reads because a cell with a confident posterior and a single
carrier is informative for linking, and reading it as unknown costs links where few samples carry a founder. On the
236 wrong-link events of 30 simulated designs the refinement objective prefers the repair of 14 events with the
released calls and of 44 with perfect alleles; of the 30 events that only perfect alleles turn, 15 turn when the
withheld cells alone are filled. Reading the withheld cells whose posterior reaches the level turns 6 of 110 events
on 12 of the designs with none lost and no planted error preferred, and a replay of the last refinement on 24
simulated chromosomes with this reading leaves 34,030 founder allele errors against 35,357, with no chromosome-scale
change.

Two other readings were tried. Reading the posterior at the three levels the emission codes have (REF, unknown, ALT:
a call from posterior 3/4) adds the cells of confidence 0.75 to 0.85, where the posterior is overconfident (about
29 % of them are wrong), and with them the search took exchanges that no other reading took: one chromosome went from
8,066 to 37,061 founder allele errors, another gained 10,112 with its long phase switches rising from 6 to 13, and a
shared test run went from 387 to 502 founder errors and misses; it was rejected. An emission that integrates over the
posterior (five allele levels in the pair codes) prefers the same repairs as this reading, about 2 % of the event
founder errors, at 1.0 to 1.3 times the kernel cost, and is not built. The posterior itself is not calibrated where it
is confident (a stated error below 1e-12 is wrong 0.03 % of the time), which no reading of it changes; those errors
are rows that are not one founder and systematic sites.

No allele is estimated here. A completion step that filled unknown alleles (a cross-fitted carrier EM, whole-bin leave-out
"cavity" fills, boundary class links and an occupancy gate) was tested against known truth on four simulated designs
and its fill posterior was not calibrated: fills it called at a
posterior of at least 0.999 were wrong 0.5 to 46 % of the time where the gate released them and 17 to 55 % where the
gate withheld them, far above the budget; a wrong fill typically copied another founder of the panel. Releasing no
fill left founder allele errors, sample genotypes, phase and parent edges unchanged on the same four designs.

Implementation: [science/assembly/prepared.py](../../haplotype_reconstruction/science/assembly/prepared.py), [stages/assembly/completion.py](../../haplotype_reconstruction/stages/assembly/completion.py).

Parameters by name: none.

Cost and scope: O(R L) per block.

<a id="u08"></a>
## u08 Founder alleles: exact binary-dosage polynomials

Enumerate the binary-dosage polynomial exactly on the admitted cube, accumulating genotype-state contributions in declared pair order. When subtraction threatens a small likelihood, recompute it as a direct positive sum. This is an arithmetic evaluation rule; it neither changes the allele prior nor invents evidence.

Implementation: [science/assembly/alleles/parameters.py](../../haplotype_reconstruction/science/assembly/alleles/parameters.py), [science/assembly/alleles/polynomials.py](../../haplotype_reconstruction/science/assembly/alleles/polynomials.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(Q); O(K^2); O(2^U). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="u09"></a>
## u09 Founder alleles: uncertain-core site posterior above the exact-enumeration ceiling

Above the exact-enumeration ceiling, run damped loopy BP, then deterministic ascent from its mode and complement. Carry the declared single/pair moves, uncertain-core cube or bounded Hamming ball, multimodality and shell guards. Nonconverged BP is flagged. This bounded approximation can withhold a release even when a mode exists.

Implementation: [science/assembly/alleles/site_posterior.py](../../haplotype_reconstruction/science/assembly/alleles/site_posterior.py).

Parameters by name: `MAX_EXACT_BITS`, `SITE_CERTAIN_NATS`, `SITE_BALL_CONFIGURATIONS`, `SITE_BALL_MINIMUM_RADIUS`, `SITE_SHELL_GUARD`, `SITE_BP_DAMPING`, `SITE_BP_TOLERANCE`, `SITE_BP_ITERATIONS`, `SITE_ASCENT_BACKSTOP`, `SITE_RECENTRE_BACKSTOP`, `SITE_IMPROVEMENT`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: m is the number of free founder alleles. BP costs O(N m²) per iteration and ascent O(N m²) per step, under their named iteration/backstop limits. An exact uncertain-core cube costs O(N (m² + 2^c)) with c <= `MAX_EXACT_BITS` (default 10). A radius-r core ball has O(c^r) support; radius three costs O(N m³) per support evaluation and O(c³) support storage, with recentring bounded by `SITE_RECENTRE_BACKSTOP`.

<a id="u10"></a>
## u10 Founder alleles: context-refit site posterior with background state

Use exact site enumeration within its ceiling and the uncertain-core route beyond it, with the context model’s background state and prior. The background state is a copy no founder explains and reads [the unexplained copy](observation.md#ux01)'s law per sample: one background copy is ALT with the sample's cohort ALT frequency, two draw the cohort genotype. Return count and posterior carrier mass separately. The caller applies its conservative support band; a mass exactly at the threshold is not silently rounded into a supporter.

Implementation: [science/assembly/alleles/parameters.py](../../haplotype_reconstruction/science/assembly/alleles/parameters.py), [science/assembly/alleles/site_posterior.py](../../haplotype_reconstruction/science/assembly/alleles/site_posterior.py).

Parameters by name: `SITE_HALF_BAND`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N (K² + 2^K)) only on the exact route, K <= `MAX_EXACT_BITS` (default 10). Above that ceiling, BP/ascent cost O(N K²) per iteration/step, followed by a bounded core cube or sparse ball as in u09. Support size, BP iterations, ascent steps and recentring limits determine the approximate route’s work; it does not enumerate an unrestricted founder cube.

<a id="u11"></a>
## u11 Hierarchy partition: informative samples, phase breaks, symmetric batches, batch cohorts

Find informative overlap with the exact evidence test, preserve existing break reasons, then introduce insufficient-joint-evidence breaks. Partition each unbroken span into symmetric size-limited batches and derive its cohort. Both sides of a break carry the reason. Batch grouping is deterministic; the completed founder rows remain immutable inputs.

Implementation: [science/assembly/hierarchy/level.py](../../haplotype_reconstruction/science/assembly/hierarchy/level.py), [science/assembly/hierarchy/batches.py](../../haplotype_reconstruction/science/assembly/hierarchy/batches.py).

Parameters by name: `batch_size`, `max_sites`, `linker`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N x proxy sites); O(n N); O(K L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="u12"></a>
## u12 Batch join sequencing, digests and reuse, linker->beam->search, canonical founder order, level output

Create join work only for multi-component batches with a usable cohort. Bind complete evidence, prepared-panel, map, parameter and alternative-branch content in the reuse digest. Run linker, endpoint beam and certified panel search, then canonicalise the resulting founder rows. Pass-through components retain their existing scientific content.

Implementation: [science/assembly/hierarchy/batch.py](../../haplotype_reconstruction/science/assembly/hierarchy/batch.py), [science/assembly/hierarchy/level.py](../../haplotype_reconstruction/science/assembly/hierarchy/level.py).

Parameters by name: `paths_per_endpoint`, `full_scores_per_kind`, `max_bins`, `tensor_budget_mb`, `recombination_tolerance`, `cost_scale`, `join`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N K^3); O(n q K^2 G^2); O(N m^2 K^3). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="u13"></a>
## u13 Alternatives carried between levels (component choices, joint branches bounded, common sites and cohort, parent-join comparison)

Match incoming alternative families to exact component spans and nominal panels before consuming them. Compute common usable sites and cohort across all admitted choices, then enumerate joint branches within the complete-family budget. Preserve unresolved correspondence/budget states and compare parent-join outcomes; never choose a convenient subset of a tied family.

Branches of one batch share their prepared panels, cohort, evidence and settings, so a branch's join search is a function of its join view alone: per input component, in local founder order, the positions, the kept mask and inference calls after the common usable-site masks, the atomic spans and which founders copy the same prepared row. Branches with equal views run one search; each maps the local outcome (row paths and the panels of its families) through its own input rows. This is exact: every branch's record equals the record of searching it alone. It merges no branches and compares no alternatives, so members that are equal only up to a relabelling of founders are still searched apart. The common case is tied input members that differ only in which of two inference-identical prepared rows a founder copies. The batch's work counters count each search once, and its `parent_shadow_join` diagnostic records the number of searches and the search each branch maps. With a tie census attached, every branch is searched, so each branch records its decisions under its own label.

Implementation: [science/assembly/hierarchy/level.py](../../haplotype_reconstruction/science/assembly/hierarchy/level.py), [science/assembly/alternatives.py](../../haplotype_reconstruction/science/assembly/alternatives.py), [science/assembly/hierarchy/batch.py](../../haplotype_reconstruction/science/assembly/hierarchy/batch.py).

Parameters by name: `BRANCH_LIMIT`, `WIDE_CLASS_QUANTA`, `refinement`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N x proxy sites). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="u14"></a>
## u14 Assembly tie rules (per-kind quanta and motions, tie-class orders, truncation, counters, canonical order)

Use named scale-aware assembly policies for likelihoods, proxy gains, beams, refinement and count decisions. Build anchored classes with explicit motion/width guards, then apply linkage, count or content secondary rules as that decision declares. Scientific priors remain fixed under reversal; stable exact-duplicate ordering applies where specified.

Implementation: [core/ties.py](../../haplotype_reconstruction/core/ties.py), [science/assembly/orders.py](../../haplotype_reconstruction/science/assembly/orders.py).

Parameters by name: `WIDE_CLASS_QUANTA`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n log n); O(n B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="u15"></a>
## u15 Records, identities, resume and readers

Read completion, joined levels, refined levels and final products through checked typed adapters. Derive expected identities from the complete upstream closure; never trust a completion flag alone. Founder-panel readers prefer a recorded refined level over its join-only level. Report join searches once at the level where they actually ran.

Implementation: [stages/assembly/records.py](../../haplotype_reconstruction/stages/assembly/records.py), [contracts/assembly.py](../../haplotype_reconstruction/contracts/assembly.py), [science/assembly/run.py](../../haplotype_reconstruction/science/assembly/run.py), [science/assembly/hierarchy/batch.py](../../haplotype_reconstruction/science/assembly/hierarchy/batch.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(sum R_b L_b). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="u16"></a>
## u16 Founder release at export (continuity cuts, content withholding, continuation records)

Apply carrier withholding before assembly-family release. Resolve correspondence, distinguish diagnostic count
verification from unresolved continuation, and use complete alternative families to cut unsupported continuity
and withhold disagreeing alleles. Overflow follows the declared smaller-count/minimum-switch prior and anchor
rules.

After a tail exchange, evaluate family membership on the pre-exchange assembly rows. Evaluate masks and r5 vetoes
on those rows with the painting relabelling applied. Carry both to the exchanged rows block by block using the
recorded origin and painting row maps. The evaluated families still determine the continuity cuts and intervals.
Reorder cut or withheld segments by content in the contig’s canonical search coding, block r5 fill on withheld
rows, and retain the final displayed row mappings.

Implementation: [science/assembly/release.py](../../haplotype_reconstruction/science/assembly/release.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(B A K log K); O(K L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="u17"></a>
## u17 Memory and scheduling estimates of join batches (decision-inert)

Calculate batch workspace/operation estimates from dimensions and report them to the engine. Shared evidence and whole-branch maxima determine storage plans. Estimates never gate a scientific decision or proof; actual memory pressure governs execution admission without changing candidate budgets.

Implementation: [science/assembly/hierarchy/costs.py](../../haplotype_reconstruction/science/assembly/hierarchy/costs.py), [science/assembly/hierarchy/level.py](../../haplotype_reconstruction/science/assembly/hierarchy/level.py).

Parameters: supplied dimensions and stage parameter records determine the execution estimates; this unit has no independent bundle setting.

Cost and scope: O(1). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj01"></a>
## aj01 Join binned emissions (robust centred site logs summed in per-block bins)

Centre robust site emissions and accumulate each sample/pair/bin in site order. Preserve the bin layout and model uniform penalty. Parallelism is across independent samples; task chunking cannot reorder a bin’s arithmetic.

Implementation: [science/assembly/join/__init__.py](../../haplotype_reconstruction/science/assembly/join/__init__.py), [science/assembly/join/emissions.py](../../haplotype_reconstruction/science/assembly/join/emissions.py), [science/assembly/join/inputs.py](../../haplotype_reconstruction/science/assembly/join/inputs.py), [science/assembly/pairs.py](../../haplotype_reconstruction/science/assembly/pairs.py).

Parameters by name: `max_bins`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S L K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj02"></a>
## aj02 Join objective V_s and LL (Viterbi over unordered path pairs; uniform penalty; free start)

Score unordered path pairs with a free-start Viterbi recurrence and the uniform copying penalty, then combine per-sample values in the declared reduction. The penalty is that of the [copying process](genetic_map.md#cp01): assembly's path strength (the cost alone, `ASSEMBLY_PATH_DIVISOR` = 1, where the batch's evidence carries the [read-sharing correction](#read-sharing); the shared path divisor where it does not) times the cost of a change across the typical gap between the batch's bins on the working map, for the largest founder count of the joined components. This base penalty is the same rule at every level of the hierarchy. A batch-length factor multiplies it: 1 while the batch's output (mean block length times blocks) has at most `LENGTH_FLAT_SITES` sites, else the square root of output sites over `LENGTH_REFERENCE_SITES`. The factor is not part of the copying model: it limits the influence of evidence accumulated over a long batch on the choice of links. It is an inherited empirical threshold, with a step from 1 to 1.58 at `LENGTH_FLAT_SITES` (without it a design with 16 founder haplotypes lost a third more founder alleles than with it); what it stands for has not been measured, and its principled form belongs with the dependence of summed site evidence. The batch's size also enters through its bins: a batch whose bins are widened to stay within `max_bins` has a larger gap between bins and a smaller base penalty. The penalty is charged once per change of a sample's unordered pair between bins, whether one homologue changes or both, an approximation of the per-homologue model. This exact objective drives all same-count comparisons. Bound and removal sums retain their specifically declared forms; an approximation is not substituted at acceptance.

Implementation: [science/assembly/join/objective.py](../../haplotype_reconstruction/science/assembly/join/objective.py), [science/assembly/pairs.py](../../haplotype_reconstruction/science/assembly/pairs.py).

Parameters by name: `COPYING_RATE`, `ASSEMBLY_PATH_DIVISOR`, `PATH_DIVISOR`, `LENGTH_FLAT_SITES`, `LENGTH_REFERENCE_SITES`. Values and provenance are in the [generated parameter reference](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md).

Cost and scope: O(S m K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj03"></a>
## aj03 Exact minimum-switch prior

Count the exact minimum changes of unordered founder-pair state among maximum-score paths (one state change can replace both homologues) and use it as a secondary representative prior. It never changes the primary likelihood or turns a lower-likelihood panel into an equal one. Count is computed on the same complete path definition.

Implementation: [science/assembly/pairs.py](../../haplotype_reconstruction/science/assembly/pairs.py), [science/assembly/join/objective.py](../../haplotype_reconstruction/science/assembly/join/objective.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(S m K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj04"></a>
## aj04 Join painting traceback with tie band

Trace the join painting with the declared tie band under both conventions. Generate painting-dependent proposals from both traces and merge their union. A traceback convention therefore supplies candidates symmetrically; it does not select a single released ancestry claim.

Implementation: [science/assembly/join/objective.py](../../haplotype_reconstruction/science/assembly/join/objective.py), [science/assembly/pairs.py](../../haplotype_reconstruction/science/assembly/pairs.py).

Parameters by name: `EXPLORATORY_PENALTY_FRACTION`, `tensor_budget_mb`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S m K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj05"></a>
## aj05 Linker observation model (proxies, emission sites, pair codes, robust float32 logs)

Build linkage proxies, selected emission sites and founder-pair codes, then float32 log emissions of the centred mixed likelihoods under the [shared observation model](observation.md), with allele misreads in the retained branch and raw cohort likelihood in the redraw and the centering denominator. Keep the model inputs separate from the join objective and from released hard calls. Proxy reduction is a proposal device, not replacement scientific evidence. The linker reads the centred view without the [read-sharing correction](#read-sharing) (the neutral view, at the batch's samples and its proxy sites); the join objective reads the corrected scoring view.

Implementation: [science/assembly/linker/emissions.py](../../haplotype_reconstruction/science/assembly/linker/emissions.py), [science/assembly/linker/proxies.py](../../haplotype_reconstruction/science/assembly/linker/proxies.py), [science/assembly/linker/em.py](../../haplotype_reconstruction/science/assembly/linker/em.py).

Parameters by name: `max_sites`, `linker`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S E C + E K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj06"></a>
## aj06 Linker within-block scan (one-switch ordered-pair chain x error-tract CTMC)

Scan the ordered-pair copying model with its one-switch and error-tract process. The tract is the run's shared tract process ([the unexplained copy](observation.md#ux01)): share `TRACT_SHARE` of a copy's length, mean length `TRACT_LENGTH_BP`. Use the scaled route when its numerical guards hold, otherwise rescore the same model in log space. A constant finite prior may use the declared offset shortcut. Numerical fallback does not truncate candidate states.

Implementation: [science/assembly/linker/scan.py](../../haplotype_reconstruction/science/assembly/linker/scan.py).

Parameters by name: `error_fraction`, `error_tract_bp`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S E K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj07"></a>
## aj07 Linker EM per gap (chains, propagation, edge counts, regularised M-step, stop rule)

For each gap, alternate the specified forward/backward expectations with regularised transition updates until the stop rule or update cap. Preserve propagation and edge-count route guards and zero-probability transitions. Concurrent gap fits merge in fixed order; the fitted linker is a proposal model, not a pedigree likelihood.

Implementation: [science/assembly/linker/em.py](../../haplotype_reconstruction/science/assembly/linker/em.py), [science/assembly/linker/kernels.py](../../haplotype_reconstruction/science/assembly/linker/kernels.py).

Parameters by name: `max_iterations`, `min_change`, `pseudo_count`, `min_log_probability`, `uniform_mix`, `learning_rate_decay`, `minimum_learning_rate`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S sum_b E_b K_b^2); O(S (K_l^2 K_r + K_l K_r^2)). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj08"></a>
## aj08 Maximum transition gap (proposal horizon)

Compute the maximum allowed transition gap and use it to bound linker/beam proposals: transitions may skip components while the expected resets of a homologue inside them, the [copying rate](genetic_map.md#cp01) times the mean span of the batch's components in Morgans, stay within `recombination_tolerance`. The rule reads the components' mean span and not the physical gaps between them. The horizon is a search restriction; it does not censor a term of the exact join likelihood.

Implementation: [science/assembly/join/beam.py](../../haplotype_reconstruction/science/assembly/join/beam.py).

Parameters by name: `recombination_tolerance`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj09"></a>
## aj09 Endpoint beam (forward pass, backward refinement, endpoint quotas, archive order)

Extend paths forward in path-major/row-minor order, deduplicate by best score, and retain endpoint score classes in content order up to the quota, splitting the cut class in that order. Apply backward refinement and the declared archive order. Reversal affects allowed content ties; endpoint quotas mean the beam is not exhaustive path enumeration.

Implementation: [science/assembly/join/beam.py](../../haplotype_reconstruction/science/assembly/join/beam.py).

Parameters by name: `paths_per_endpoint`, `WIDE_CLASS_QUANTA`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(q K^2); O(n q K^2 G); O(q K^2 log). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj10"></a>
## aj10 Constant-transition Cartesian family (first-covering proposals)

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

When transitions are constant, construct the first-covering Cartesian paths with the order specified for initial pools, anchors and beam reruns. Deduplicate without replacing original-pool positions. The shortcut preserves its proposal order, which subsequent bounded search can observe.

Implementation: [science/assembly/join/beam.py](../../haplotype_reconstruction/science/assembly/join/beam.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(B G K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj11"></a>
## aj11 Path linkage score (linker data criterion inside LL tie classes)

Within an ordinary likelihood tie class, compare linker scores in their own classes before content. Use panel linkage for panel choices, added-path linkage for births and negative removed-path linkage for deaths. Compute links only when needed; linkage never overrides a decisive likelihood difference.

Implementation: [science/assembly/join/beam.py](../../haplotype_reconstruction/science/assembly/join/beam.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(n G). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj12"></a>
## aj12 Search start (anchor panels)

Score all anchor starts, rank by the start likelihood policy at the trial scale, then linkage and panel content. A fully symmetric class invokes the count/minimum-switch representative prior and records its replayable choice. The first enumerated anchor has no unconditional preference.

Implementation: [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(n S m K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj13"></a>
## aj13 Panel-search main loop (phase order, certification flags)

Run tier one, then death/birth count work at a stall. Extend the pool and repeat count work only if its content changes, then run tier two and duplicate-seed count work. Escalate the saturation ladder, then terminal plateau continuation. Preserve the sweep/count/quota state and exact stop/certification branches; event counters advance only for work that runs.

Implementation: [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `paths_per_endpoint`, `POOL_QUOTA_DOUBLINGS`, `POOL_EXTENDED_DOUBLINGS`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Data-dependent sweeps, count changes and rungs; local backstops do not bound the whole search.

<a id="aj14"></a>
## aj14 Same-count admissibility and improvement threshold

Test same-count admissibility on the slot-level edit witness before deduplicating target panels. Seed refits use their explicit exemption. Require a gain strictly above the named improvement tolerance; equality is not improvement. A canonical target alone cannot prove that its generating edit was admissible.

Implementation: [science/assembly/join/diagnostics.py](../../haplotype_reconstruction/science/assembly/join/diagnostics.py), [science/assembly/join/moves.py](../../haplotype_reconstruction/science/assembly/join/moves.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `near_identity`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K^2 B); O(K B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj15"></a>
## aj15 Tier-1 proposal generators (fixed-painting fields, novelty, static gains, votes, permutations)

Generate replacement, novelty, local, one-sided, splice, cycle and switch-based edits from both paintings and fixed-field evidence. Merge duplicate edit scores by the declared maximum rule. Preserve permutation-construction order and pass caps; these bounded generators do not enumerate every possible panel edit.

Implementation: [science/assembly/join/proposals.py](../../haplotype_reconstruction/science/assembly/join/proposals.py).

Parameters by name: `EXPLORATORY_PENALTY_FRACTION`, `full_scores_per_kind`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S m K^2); O(S m K K_b); O(S m K |C|). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj16"></a>
## aj16 Tier-1 sweep (per-kind truncation, witness choice, exact scoring, winner)

Visit proposal kinds in the fixed order, rank proxy gains and admit complete cut classes within each kind’s allowance. Materialise edits, skip no-ops, reject inadmissible witnesses, deduplicate targets and score exact candidates. Select the winner with the likelihood/linkage/content policy and preserve alternative-family evidence.

Implementation: [science/assembly/join/proposals.py](../../haplotype_reconstruction/science/assembly/join/proposals.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `full_scores_per_kind`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S m K^2 + K^2 B log K). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj17"></a>
## aj17 Exclusion forwards and two-region bounds (incl. pair-segment programme)

Compute exclusion forwards and two-region upper bounds, including pair-segment bounds. Apply the named exclusion margin when deciding which moves or samples need exact work. A bound must certify its skip; unresolved margins continue to exact scoring rather than become implicit zero gains.

Implementation: [science/assembly/join/certify.py](../../haplotype_reconstruction/science/assembly/join/certify.py), [science/assembly/join/moves.py](../../haplotype_reconstruction/science/assembly/join/moves.py), [science/assembly/join/pair_segments.py](../../haplotype_reconstruction/science/assembly/join/pair_segments.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(S m K² + K² B log K) proposal work plus admitted exact scores. The direct finite-grid route can be quartic in K; this unresolved cost is documented separately from the natural-domain refit cost.

<a id="aj18"></a>
## aj18 Sparse exact replacement scores

Use bulk bounds to discard clearly inactive samples, then tighter move bounds and exact sparse trial scores for unresolved samples. Other samples retain their exact lower/base value under the declared relative band. Reuse a removal bound only for its matching removed slot, including duplicate-path cases.

Implementation: [science/assembly/join/certify.py](../../haplotype_reconstruction/science/assembly/join/certify.py).

Parameters by name: `tolerance`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S' m K^2); O(S m K). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj19"></a>
## aj19 Suffix-exchange (splice) table and the selected splice's forward rescore

Build the suffix-exchange score table lazily for the tier-two pass and use its total for admission and flat-neighbour observation. Rescore the selected splice by the ordinary sorted-panel forward to establish its continuing baseline. Preserve the declared acceptance point; do not add a second threshold test after selection.

Implementation: [science/assembly/join/splice.py](../../haplotype_reconstruction/science/assembly/join/splice.py), [science/assembly/pairs.py](../../haplotype_reconstruction/science/assembly/pairs.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(S m K^2 + S B K^3). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj20"></a>
## aj20 Tier-2 certification pass (bounded neighbourhood, best-first exact scoring, choice, flat neighbours)

Enumerate pool and structural moves in canonical kind/slot/block order, compute bounds, then score promising moves best-first. Preserve seed-refit slot restrictions and the bounded neighbourhood. Rank exact candidates, record flat neighbours and accept the declared winner; certification applies to this neighbourhood, not all conceivable edits.

Implementation: [science/assembly/join/moves.py](../../haplotype_reconstruction/science/assembly/join/moves.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `WIDE_CLASS_QUANTA`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N m K (|C| + K^2)); O(N m^2 K^3). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj21"></a>
## aj21 Count step: deaths (pure-path cleanup, best death candidate, death test)

Compute all removal scores, prefer paths lacking their own sequence when present, and select the least-cost death using likelihood, negative linkage and content ties. Pure cleanup uses its explicit point rule; otherwise evaluate the sequence-shadow family. Record count ambiguity and update cycle state on deletion.

Implementation: [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py), [science/assembly/join/diagnostics.py](../../haplotype_reconstruction/science/assembly/join/diagnostics.py).

Parameters by name: `near_identity`, `cost_scale`, `shadow_combinations`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(shadow_combinations S m K²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj22"></a>
## aj22 Count step: births (novelty, bound screen, best-first exact, winner, trap indicators, birth memo)

Enumerate distinct novel pool paths, bound per-sample birth gains and require both total and leave-one-out support. Retain pure-mosaic trap indicators separately. Score passing novel paths best-first, select a winner under the count/likelihood rules and lazily resolve its reported bootstrap band.

Implementation: [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py).

Parameters by name: `WIDE_CLASS_QUANTA`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(shadow_combinations S m K²) when the complete shadow family is evaluated.

<a id="aj23"></a>
## aj23 Duplicate-seed births (seed choice, concurrent refits, settle, acceptance)

When the ordinary birth search has no accepted birth and supplies a chimera indicator, duplicate every selected founder. Refit every seed copy with restricted slot moves, settle pure-path cleanup/death tests, then compare surviving improvements. Preserve survivor alternatives and revisit checks; acceptance can be a count birth or same-count seed swap. Seed admission is not restricted by indicator gains or coverer ranks. Endpoint selection, tie census kinds, symmetric nulls, bootstrap streams and shadow families retain their existing rules.

Implementation: [science/assembly/count_rule/parameters.py](../../haplotype_reconstruction/science/assembly/count_rule/parameters.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `BIRTH_SETS`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K) fitted seeds, O(N L K³) per count round under the quadratic fixed-K work model. Repeated count rounds can make a pass quartic; this is not a cubic bound for the complete join search. Fixed-K search iterations and shadow-family work are additional factors. Candidate scratch grows with samples times sites times K. Refinement round counts are reported in [costs](../developer/costs.md#natural-domain-count-refits).

<a id="aj24"></a>
## aj24 Count cycles, born-path freeze and count-state revisits

Propagate born-path tags through same-count edits, record deletion cycles and freeze births when the declared cycle rule applies. Detect revisited count states and retain the associated ambiguity status. Tags, cleanup history and count-state visits are decision-bearing state, not disposable diagnostics.

Implementation: [science/assembly/count_rule/criterion.py](../../haplotype_reconstruction/science/assembly/count_rule/criterion.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Linear in the represented panel/family memberships, plus canonical set ordering.

<a id="aj25"></a>
## aj25 Backstops (sweep/count/pool) and final death-test census

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Apply sweep, count and pool backstops at their declared points; a count backstop freezes births/seed swaps while deaths continue. Run the final death-test census only on the specified terminal branches. A backstop stop is uncertified and must not be labelled exhaustive convergence.

Implementation: [science/assembly/count_rule/parameters.py](../../haplotype_reconstruction/science/assembly/count_rule/parameters.py), [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py), [science/assembly/join/diagnostics.py](../../haplotype_reconstruction/science/assembly/join/diagnostics.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `SWEEP_BACKSTOP_BASE`, `SWEEP_BACKSTOP_PER_ROW`, `COUNT_BACKSTOP_BASE`, `COUNT_BACKSTOP_PER_ROW`, `POOL_EXTENDED_DOUBLINGS`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: One symmetric shadow-family evaluation per final path; its combination budget limits evaluated alternatives.

<a id="aj26"></a>
## aj26 Pool extension and the saturation ladder

Extend endpoint quotas using current multiplicities, retaining original-pool order before new beam paths. Test only newly added paths on each saturation rung and preserve quota/ladder progression. Compare ordered pool content for repeated work, so cache identity and eviction cannot create extra count decisions.


Implementation: [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `paths_per_endpoint`, `POOL_QUOTA_DOUBLINGS`, `POOL_EXTENDED_DOUBLINGS`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n q K²); O(paths_per_endpoint · 2^POOL_EXTENDED_DOUBLINGS · B K). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj27"></a>
## aj27 Search tie handling and the representative prior (release families)

Form likelihood classes, then linkage classes within ordinary ties, then content order. For fully symmetric panels, prefer smaller count and exact minimum switches, carrying the full replayable release family. Wide classes keep their declared value priority. Reversal changes only the remaining arbitrary convention.

Implementation: [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `WIDE_CLASS_QUANTA`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n log n). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj28"></a>
## aj28 Terminal plateau continuation

Collect observed terminal plateau panels with the nominal panel and select the symmetric winner family. Continue only through not-yet-certified eligible members, preserving counters and quota; stop when the episode is covered. A nominal panel outside the selected family does not acquire a fabricated continuation choice.

Implementation: [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `WIDE_CLASS_QUANTA`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: One full score per continued panel and minimum-switch scoring per retained family member.

<a id="aj29"></a>
## aj29 Bounded original-input replays and terminal resolution

Replay bounded original-input branches in FIFO prefix order, verifying the expected decision kind/source/panel set at each forced choice. Queue complete novel alternatives; stop on mismatch or whole-family budget overflow. Exclude the declared seed choices from forcing and record incomplete resolution rather than selecting a convenient subset.

A replay that reaches the complete search state of an earlier execution merges into it. At every sweep boundary after an execution's forced prefix (after the primary's first serialized choice), the search digests its complete state: the panel with its per-sample scores and likelihood, the ordered candidate pool, born tags, freeze flags, count history and tallies, the counters that name decision sources, the terminal plateau episode and the loop's quota, ladder and pass counters (`PanelSearch.STATE_FIELDS` and the loop state; constants of the join, pure caches, append-only records and work counters are excluded, and a test classifies every attribute). The search is deterministic and every later choice of both executions takes its default, so a replay whose digest equals a completed execution's at some boundary would repeat that execution's continuation exactly: it stops there and adopts it (its later choices, records, families, final panel and counters). Its records equal the full replay's; its work and tie counters count only what ran, and the join records the merge (`replay_merges`, `replay_merged_sweeps`, the replay event's `merged_branches`). Replays that are alias images of the primary to the end, or that diverge, never merge and run in full. Cost: one SHA-256 of the state per boundary, the pool digested once per pool.

Implementation: [science/assembly/join/__init__.py](../../haplotype_reconstruction/science/assembly/join/__init__.py), [science/assembly/join/alternatives.py](../../haplotype_reconstruction/science/assembly/join/alternatives.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `MAX_BRANCHES`, `join`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: A bounded number of complete join searches under the continuation-leaf budget; each retains its own search cost.

<a id="aj30"></a>
## aj30 Effective-carrier criterion and founder cost (shared count rule)

Compare larger and smaller panels using effective-carrier support, leave-one-out support and the shared founder-cost criterion. Apply strict inequalities and the declared first-maximum sample rule. The total improvement and sequence-specific improvement are separate requirements; one large carrier cannot replace independent support.

Implementation: [science/assembly/count_rule/__init__.py](../../haplotype_reconstruction/science/assembly/count_rule/__init__.py), [science/assembly/count_rule/criterion.py](../../haplotype_reconstruction/science/assembly/count_rule/criterion.py), [science/assembly/count_rule/parameters.py](../../haplotype_reconstruction/science/assembly/count_rule/parameters.py).

Parameters by name: `cost_scale`, `TOP_SAMPLES`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S); O(S log S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj31"></a>
## aj31 Bootstrap ambiguity band (seed key, draws, shadow family, lazy resolution)

Derive the bootstrap stream from its named content key and retain the exact generator/draw schedule. Share draws across a shadow family and reuse identical shadow vectors. Resolve bands lazily for reported count decisions only; cache timing cannot change which scientific test is reported.

Implementation: [science/assembly/count_rule/criterion.py](../../haplotype_reconstruction/science/assembly/count_rule/criterion.py).

Parameters by name: `bootstrap_resamples`, `bootstrap_level`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(R S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj32"></a>
## aj32 Row geometry (private cells, nearest rows, near identity, novelty)

Compute integer row distances, private cells, nearest-row choices, near-identity classes and novelty with declared content ties. Cache only exact geometry keyed by its complete dependencies. Geometry constrains proposals and shadows; it does not itself release an allele.

Implementation: [science/assembly/count_rule/geometry.py](../../haplotype_reconstruction/science/assembly/count_rule/geometry.py), [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py).

Parameters by name: `near_identity`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(L_b); O(B); O(K^2 B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj33"></a>
## aj33 Shared sequence-shadow family decision

Construct the complete sequence-shadow choice product when it fits the budget and the total test passes; otherwise evaluate only the declared incumbent shadow and mark completeness honestly. Reduce decisions in the specified reject/margin order. Both join and refinement use this rule. The conventional incumbent follows RowGeometry.reverse (lowest nearest row normally, highest under reversal). Only a passing total with budget overflow is count_unverified. Opposed evaluated verdicts withhold without forcing bootstrap ambiguity. The published shadow prior is `smaller_k+nearest_shadow`. Scores and diagnostic arrays follow canonical Cartesian order; exact ties in (accept_larger, margin, sequence LOSO margin) select the first canonical member normally and the last under reversal. Strictly smaller decision keys always take precedence. Verification depends on enumeration admission alone.

Implementation: [science/assembly/count_rule/shadow_family.py](../../haplotype_reconstruction/science/assembly/count_rule/shadow_family.py), [science/assembly/count_rule/geometry.py](../../haplotype_reconstruction/science/assembly/count_rule/geometry.py), [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py), [science/assembly/refinement/count.py](../../haplotype_reconstruction/science/assembly/refinement/count.py).

Parameters by name: `shadow_combinations`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(shadow_combinations S m K²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj34"></a>
## aj34 Count-rule bound tests used by founder refinement

Apply the shared strict total and sequence count bounds to refinement candidates before expensive refits. A bound can certify acceptance/rejection only under its stated operands; unresolved intervals continue to the exact criterion. Use the same effective-carrier definitions as the join count rule.

Implementation: [science/assembly/count_rule/criterion.py](../../haplotype_reconstruction/science/assembly/count_rule/criterion.py).

Parameters by name: `tolerance`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(shadow_combinations S m K²) for the bounded family scoring route.

<a id="aj36"></a>
## aj36 Join record key and schema (joins/<digest>)

Bind the complete join input and parameter closure into a content digest, publish one checked result and reuse it only on exact derivation agreement. Keep level-plan spans and diagnostic census labels separate from scientific identity. Physical record location and cache object identity do not choose the search path.

Implementation: [stages/assembly/records.py](../../haplotype_reconstruction/stages/assembly/records.py), [science/assembly/hierarchy/batch.py](../../haplotype_reconstruction/science/assembly/hierarchy/batch.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(sites x K). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<!-- named mechanism anchors -->

## Named mechanisms

<a id="alleles"></a>

**Alleles:** see [U08](#u08).

<a id="completion"></a>

**Completion:** see [U03](#u03) (no allele is filled before assembly).

<a id="evidence"></a>

**Evidence:** see [U01](#u01).

<a id="founder-allele-posteriors"></a>

**Founder allele posteriors:** see [U08](#u08).

<a id="hierarchy"></a>

**Hierarchy:** see [U11](#u11).

<a id="linker"></a>

**Linker:** see [AJ05](#aj05).

<a id="release"></a>

**Release:** see [U16](#u16).


Evidence-v2 inputs remain compact in the chain cache. `AssemblyEvidenceSource` expands a coded source directly into its final neutral float64 and scoring float32 arrays one sample at a time; it never creates another whole-contig raw float64 buffer. The coded mask is reconstructed one sample at a time into the active assembly mask; no full mask is held in its cached source. Mask values, the literal missing-cell value and the float32 cast point are unchanged. Fully dense, already neutral inputs retain the read-only borrowing route. The compact raw source can remain cached for subsequent selection without retaining assembly's dense views.

### Execution order and CPU lending

Independent joined batches and refinement components carry dimension-only work
estimates (samples, sites and founder-state/refit work). The engine starts larger
ready units first; dependencies still separate hierarchy levels and result gathers
still visit genomic component order. Synchronous context joins use the same batch
cost ordering and keyed composition. A level's straggler batches (at least twice the level's upper-median
work estimate) start on a minimum team of one thread per 64 informative samples within their
sample width ([eng-23](execution.md#eng-23)); the team is a CPU minimum only.

Stage expansion preserves the enclosing graph task's declared CPU maximum,
rather than freezing the share passed when its parent first started. A join's
CPU ceiling covers its independent count refits. Each sample kernel is
separately capped at the useful sample width, so that width does not restrict the
entire refit family. The team is sized so that each thread would take a grain of at most
`SAMPLES_PER_THREAD` (8) samples; in refinement the grain is only as many samples as
carry `THREAD_WORK_FLOOR` site-diplotype cells (a scheduling estimate: component sites x
K² per sample), so a 40-sample component of 300,000 sites can use 40 threads rather than
5. A limited CPU share can still give a thread more samples than the grain. Team size changes scheduling only. Engine child budgets split the current
task allowance and lend finished children's CPUs at later kernel boundaries.
Refit results return to their original indices before the existing count, tie and
acceptance rules run. Neither completion order nor team size chooses a founder
count, search history or released panel.

### Kernel registration and warm-up

Preloading the assembly stage registers its numerical kernel closure, including
join, linker, refinement-proposal and polish modules that ordinary execution may
import only on first use. Registration declares argument types and compiles
nothing. It lets the engine's initial warm-up plan include these kernels before
an assembly worker reaches them. Supported storage signatures include immutable,
noncontiguous shared GL and immutable local row codes; storage layout does not
select a different objective or search.

Parallel warm-up and scientific workers must use the same explicit run cache,
code identity and compilation target. A separate consumer process verifies disk
cache use; same-process reuse alone cannot establish it. Completing the relevant
compile tasks before first scientific use is an application scheduling policy.
A run that allows scientific tasks to race those tasks can still pay compilation
cost in a worker, even with complete declarations. Init and scientific wall time
are reported separately so a moved cost remains visible.


Cooperative reconstruction claims the existing prepared-panel product (`completion`) before publishing it.
Plans, evidence views and resident continuations remain local to each invocation; no claim spans an asynchronous
expansion.
