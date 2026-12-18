# Assembly and founder release

Assembly joins local panels into component paths, compares founder counts and releases conservative allele/identity claims. Its bounded seed, join and continuation searches are distinct from proof of a global optimum. N is evidence samples, S the selected scoring samples, L sites, B blocks, K founder rows, R prepared rows and Q unordered founder-pair states. Context and final assemblies have different stopping roles. Search-dependent costs include natural-domain count refits and repeated count rounds; a complete pass is not guaranteed cubic.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="u01"></a>
## u01 Assembly evidence view (neutralised founder evidence, float32 views, neutral release)

Construct neutral founder-visible evidence and the declared scoring view in float32, preserving positions and observation masks. Decoding into shared storage and copying a supplied evidence record must agree. Release the neutral view only at its declared lifetime boundary.

When every discovery site is kept and no founder sample is excluded, the evidence contract already makes every unobserved raw GL triple exactly 1/3. For dense raw inputs the contig adapter borrows read-only observation views in this case, and owns only the float32 scoring/neutral copies. Coded inputs expand directly to the active consumer's neutral, scoring and observation arrays. Other inputs use the original masking/copy route; generic likelihood callers keep that route by default. A consumer's release of its neutral field cannot invalidate another view or the raw evidence.

The application chain caches count-free raw/founder evidence. An `AssemblyEvidenceSource` carries only immutable inputs through selection; the assembly consumer constructs its own view on demand. Scoring and masked-neutral arrays are not kept in the chain cache between consumers.

<a id="read-sharing"></a>
**Read sharing.** The neutral view is the centred view itself; the scoring view carries one correction. The objectives that read the scoring view (the joins' binned emissions, the count step, founder refinement with its proposals and guard, the diplotype and site exchanges) score a sample's sites as independent observations. Reads span sites, and what neighbouring sites share is which homologue their reads sampled: a heterozygote covered by one homologue's reads looks homozygous at every site of the stretch, and site by site it is charged the heterozygote's penalty again at each. The scoring view removes the repeated part. Call a sample's *objective sites* the kept sites with a called row of the role's selected panels at which its likelihoods are informative. At an objective site j that looks homozygous (max(L(0), L(2)) > L(1)),

    log L'(1) = log L(1) + phi_j (log max(L(0), L(2)) - log L(1)),    phi_j = (l_j + r_j) / 2,

where l_j and r_j are the *stay probabilities* of the sample's single-homologue read classes towards j from its left and from its right, under its library's fitted three-class [read chain](painting.md) (reads of both homologues, of homologue 1 only, of homologue 2 only). The left term counts only when the sample's previous informative site also looked homozygous, and the right term only when its next informative site does; a term that does not count is 0, so a site with a homozygous-looking neighbour on one side only is corrected at half that side's stay probability. For a single-homologue class h, s_h is the probability that the class persists from the sample's previous objective site to j (the diagonal entry of the chain's operators composed over the sites between); l_j is the mean of s_1 and s_2, clipped to [0, 1]. The right term is the same persistence read backwards from the sample's next objective site n by Bayes' rule on the site class laws: for class h it is law_j(h) s_h(j to n) / law_n(h), and r_j is the mean over the two classes, clipped to [0, 1]. The correction is therefore the same when the chromosome is read in the opposite direction. Only the heterozygote of the raw triple moves: L(0) and L(2) are unchanged there, and the corrected triple is then centred as every other cell on its own cohort likelihood (with the outlier mixture and the allele misread), so in the centred view the homozygote values of a corrected cell fall where its heterozygote rises; the floor and the predictive codes of pairs with unknown alleles read those centred values.

Two memories run along a sample, over the whole contig. The stay probabilities restart at each of the sample's objective sites and compose the chain over every site in between. The condition on a neighbouring site is the look of the sample's previous (for the left term) or next (for the right term) informative kept cell, whether or not an objective reads that site: next to a cell that showed both alleles that side contributes nothing (the reads were sampling both homologues, so the look is a change of read class and evidence against a heterozygous pair), and a homozygous-looking kept cell that no objective reads lets the neighbouring objective site be corrected from its side. A site between two cells that showed both alleles is charged in full. At a sample's first objective site the left term is 0 and at its last the right term is 0; the other term can still count, so both sites can be corrected. phi is 0 for a sample that bypasses the read state (deep at every site): its cells stay the uncorrected ones bit for bit. It is not 0 where no read is shared: a class then persists only by chance, and s_h is the site's class law of h (the chance that fresh reads again cover one homologue, one half at depth 1). A library without detected read sharing takes the same chain at survival zero and is corrected by that mass. The rule exchanges with REF and ALT, reads no panel and adds no declared constant.

What it replaces and why. Without the correction the join and the refinement's proposal surrogate need the cost of a change multiplied by the shared path divisor (4), which stands for this dependence. The figures that follow were measured with the one-sided form of the rule that came before the present one (the left term alone, at full weight) and have not been measured again with the two-sided form. On known truth (71 simulated contigs of ten designs, the best path on the true panel under the refinement objective), the sample-sites given a wrong founder pair fell on long reads from 5.2 % (divisor 4, no correction) to 0.59 % with the correction at the copying model's own cost (the exact read-state kernel: 0.27 to 0.49 %), on short reads from 0.061 % to 0.048 %, and on the clean control from 0.084 % to 0.053 %, where the correction with divisor 4 was worse than without (lab435, agents/d2_objective). No planted tail exchange, merge or drop of founder rows was preferred on the corrected evidence. A second form was tried in its place: the shared-read fraction the chain implies, q_h = 2 s_h^(1/n) - 1 at the implied depth n = -log2 law_j(h) (n reads each kept or drawn afresh from either homologue persist with probability ((1 + q) / 2)^n), which is zero without shared reads. It reaches nearly the same paths on the true panel (0.70 % on long reads, 0.047 % on short reads, 0.055 % on the clean control), but in whole-pipeline runs it made a wrong link or lost a founder row at junctions with few carriers on each of three clean long-read seeds, where the stay probability did not (lab435); the stay probability was kept. Neither form has a measured margin at those junctions: the outcome there follows the search's trajectory. Its known weakness is the one the second form removes: it is not zero without shared reads and it falls with depth at a fixed shared fraction, so part of what it does is a depth-dependent discount of independent evidence. What the correction misses against the read-state kernel: persistence is charged only where a pair's two founders differ, so the edges of homozygous-by-descent segments are located less sharply. The floor of the centred site term is still needed.

The strength follows the view, per role and contig. The view carries the correction when at least one of its cells differs from the centred view; its joins and its refinement surrogate then charge the copying cost alone (`ASSEMBLY_PATH_DIVISOR`, 1). Where no cell differs the scoring view is the centred view bit for bit and both keep the shared path divisor, because the cost alone on uncorrected evidence failed on known truth: that is the case with `[assembly] read_classes = 1`, and for a contig all of whose samples bypass the read state. One function decides it from the view (`science.assembly.parameters.path_strength`); the join's settings and the refinement's carry the view's flag, and their identities bind it. The view is corrected per sample: one sample with a corrected cell makes the strength the cost alone for the whole contig, and the samples deep at every site then read the uncorrected evidence at that strength. A library without read sharing is corrected by the chance mass above and read at the cost alone; neither the known-truth check nor the whole-pipeline comparisons covered such a library: every library of every design, the short-read ones included, shares reads.

Not corrected: the neutral view (level planning and the linker read it: the linker's model was not tested on the corrected view); discovery and local selection (there the correction removes true homozygotes' evidence); and the painting. The chain is opened by [stages/assembly/read_memory.py](../../haplotype_reconstruction/stages/assembly/read_memory.py) from the painting's read-state builder fitted from the evidence records with the run's detection threshold, own classes only, always three classes here. Its identity (the read-state settings, every analysed contig's evidence identity and the observation product) is bound into every assembly role's identity. The corrected cells pass through an exponential and a logarithm, so the last bits of the scoring view, and with them the identity of a join (which binds the digest of its evidence), can differ between node types with different mathematical libraries: a level resumed on another node type then computes its joins again instead of reusing them, a cost and never a different kind of result.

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
posterior local selection stored for the allele, calibrated against held-out carriers and failed sites
([di30](discovery.md#di30)) and then read at the same level with the supporter rule left out: ALT when
P(ALT) reaches the level, REF when P(REF) does, unknown otherwise and at every not-kept site. The stored posterior
is not the probability the release tested: it includes the founder prior's log odds at the site, and the release
probability is computed from the reads alone ([ls21](selection.md#ls21)). `inference` is therefore not a superset
of the released calls: an allele that is rare in the cohort can be released and still be unknown here. A posterior exactly at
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

BP uses the incoming odds from the previous iteration for every bit in a sample, including direct positive-sum evaluations on cancellation. For a bounded ball, add the core complement of every selected centre before deduplicating the union, including distant complements. This preserves a partner for every retained configuration at up to twice the support cost. Score each configuration with its own full likelihood and prior. Background frequencies and fixed non-core alleles can favour one partner over the other.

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

The batch's founder path code (aj30) is read from its prepared blocks' row counts.

Parameters by name: `paths_per_endpoint`, `full_scores_per_kind`, `max_bin_morgans`, `min_bin_sites`, `bin_merge_max_morgans`, `length_reference_morgans`, `length_reference_sites`, `tensor_budget_mb`, `recombination_tolerance`, `join`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N K^3); O(n q K^2 G^2); O(N m^2 K^3). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="u13"></a>
## u13 Alternatives carried between levels (component choices, joint branches bounded, common sites and cohort, parent-join comparison)

Match incoming alternative families to exact component spans and nominal panels before consuming them. Compute common usable sites and cohort across all admitted choices, then enumerate joint branches within the complete-family budget. Preserve unresolved correspondence/budget states and compare parent-join outcomes; never choose a convenient subset of a tied family.

Branches of one batch share their prepared panels, cohort, evidence and settings, so a branch's join search is a function of its join view alone: per input component, in local founder order, the positions, the kept mask and inference calls after the common usable-site masks, the atomic spans, which founders copy the same prepared row, and the inference calls of the rows they copy at every site, the common usable-site masks aside (the count rule's founder gate reads them at every kept site, [aj37](#aj37)). Branches with equal views run one search; each maps the local outcome (row paths and the panels of its families) through its own input rows. This is exact: every branch's record equals the record of searching it alone. It merges no branches and compares no alternatives, so members that are equal only up to a relabelling of founders are still searched apart. The common case is tied input members that differ only in which of two inference-identical prepared rows a founder copies. The batch's work counters count each search once, and its `parent_shadow_join` diagnostic records the number of searches and the search each branch maps. With a tie census attached, every branch is searched, so each branch records its decisions under its own label.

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
## aj01 Join binned emissions (symmetric equal-Morgan per-block bins)

Partition each input component into chromosome-mirror-symmetric equal-Morgan emission bins of genetic width at most `max_bin_morgans` (`0.0005` M = `0.05` cM; `morgan_join_bins`): intervals are measured symmetrically from both component ends with a dedicated centre slot for exact-midpoint sites when the interval count is even, empty intervals are omitted, and zero-span coldspots or single-site components collapse to one bin. When an input component has multiple bins and any bin holds fewer than `min_bin_sites` (`5`) sites, a mirror-symmetric round-based coalescing pass (`_symmetric_coalesce_bins`) contracts maximal runs of local-best eligible adjacent edges (ranked by merged genetic span, then site count, then physical bp span) whenever either bin has fewer than `min_bin_sites` sites and their combined genetic span stays at most `bin_merge_max_morgans` (`0.005` M = `0.50` cM, within coordinate-scaled ULP tolerance); this guards sparse arrays against 1-SNP bin proliferation while remaining an exact no-op on dense WGS where every bin already holds at least `min_bin_sites` sites. Each kept bin carries its endpoint-midpoint cumulative Morgan centre `0.5 * (M[start] + M[stop - 1])`. Centre robust site emissions and accumulate each sample/pair/bin in site order. Parallelism is across independent samples; task chunking cannot reorder a bin’s arithmetic.

Implementation: [science/assembly/join/__init__.py](../../haplotype_reconstruction/science/assembly/join/__init__.py), [science/assembly/join/emissions.py](../../haplotype_reconstruction/science/assembly/join/emissions.py), [science/assembly/pairs.py](../../haplotype_reconstruction/science/assembly/pairs.py).

Parameters by name: `max_bin_morgans`, `min_bin_sites`, `bin_merge_max_morgans`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S L K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj02"></a>
## aj02 Join objective V_s and LL (Viterbi over unordered path pairs; per-edge Morgan penalties; free start)

Score unordered path pairs with a free-start Viterbi recurrence and per-edge Morgan copying penalties `penalties[t]`, then combine per-sample values in the declared reduction. Every join recurrence (`science/assembly/join/objective.py`, `science/assembly/join/certify.py`, `science/assembly/join/pair_segments.py`, `science/assembly/join/proposals.py`, `science/assembly/join/splice.py`, `science/assembly/join/search.py` and `science/assembly/join/count_step.py`) consumes the per-edge penalty array built in `science/assembly/join/emissions.py`. Across edge `(t - 1) -> t` separated by `d_t = max(0, M_bin[t] - M_bin[t - 1])` Morgans between adjacent bin endpoint midpoints, the base penalty is assembly's path strength (`ASSEMBLY_PATH_DIVISOR` = 1 where the batch's evidence carries the [read-sharing correction](#read-sharing); `PATH_DIVISOR` where it does not) times the [copying process](genetic_map.md#cp01)'s switch cost `switch_cost(reset_probability(d_t, COPYING_RATE), K)` (floored via `RESET_PROBABILITY_FLOOR`) for the largest founder count `K` among the batch's input components. Every per-edge penalty is multiplied by the continuous Morgan batch-length factor with sparse-array site guard `length_factor(L_M, n_sites) = max(1.0, sqrt(min(L_M / length_reference_morgans, n_sites / length_reference_sites)))`, where `L_M = M[-1] - M[0]` is the batch's total genetic span in Morgans, `n_sites` is the batch's total site count, `length_reference_morgans = 0.015` M (`1.5` cM), and `length_reference_sites = 2000` sites. Dense WGS and zero-recombination coldspots (where `n_sites / length_reference_sites >= L_M / length_reference_morgans`) remain governed purely by `L_M / length_reference_morgans` (marker-density- and coldspot-invariant), while sparse arrays with fewer than `length_reference_sites` sites are protected against Morgan penalty inflation; the factor is continuous and exact chromosome-mirror symmetric. The penalty is charged for each homologue that changes path, as founder refinement charges it ([rs01](refinement.md#rs01)): with R[x] the best score of a state holding path x and G the best of all, `S_t{a, b} = max(S_(t-1){a, b}, max(R[a], R[b]) - penalties[t], G - 2 penalties[t]) + e`, the same compiled transition. This exact objective drives all same-count comparisons, removals, splices, births and paintings. The bounds that exclude moves ([aj17](#aj17)) charge a change of both homologues once, which can only raise a score, so they stay upper bounds; they are never substituted at acceptance.

Implementation: [science/assembly/join/objective.py](../../haplotype_reconstruction/science/assembly/join/objective.py), [science/assembly/join/emissions.py](../../haplotype_reconstruction/science/assembly/join/emissions.py), [science/assembly/join/certify.py](../../haplotype_reconstruction/science/assembly/join/certify.py), [science/assembly/join/pair_segments.py](../../haplotype_reconstruction/science/assembly/join/pair_segments.py), [science/assembly/join/proposals.py](../../haplotype_reconstruction/science/assembly/join/proposals.py), [science/assembly/join/splice.py](../../haplotype_reconstruction/science/assembly/join/splice.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py), [science/assembly/pairs.py](../../haplotype_reconstruction/science/assembly/pairs.py).

Parameters by name: `max_bin_morgans`, `length_reference_morgans`, `length_reference_sites`, `COPYING_RATE`, `ASSEMBLY_PATH_DIVISOR`, `PATH_DIVISOR`. Values and provenance are in the [generated parameter reference](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md).

Cost and scope: O(S m K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj03"></a>
## aj03 Exact minimum-switch prior

Count the exact minimum number of homologue changes among maximum-score paths (a bin where both homologues change counts two) and use it as a secondary representative prior. It never changes the primary likelihood or turns a lower-likelihood panel into an equal one. Count is computed on the same complete path definition.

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
## aj05 Linker observation model (endpoint-anchored Morgan proxies, emission sites, pair codes, robust float32 logs)

Build linkage proxies, selected emission sites and founder-pair codes, then float32 log emissions of the centred mixed likelihoods under the [shared observation model](observation.md), with allele misreads in the retained branch and raw cohort likelihood in the redraw and the centering denominator. When an input component has at most `max_sites` (`2000`) usable sites, every usable site is kept unchanged. For larger components, `science/assembly/linker/proxies.py` locks the first and last `endpoint_anchors` (`200`) usable sites so component boundaries stay densely anchored, caps contiguous interior zero-Morgan coldspot plateaus ($\Delta M = 0$) within the genetic map's knot span `[knots[0], knots[-1]]` to at most `coldspot_cap` (`64`) sites via a streaming plateau-cap kernel (`_cap_plateaus_kernel`), and allocates the remaining interior budget across an odd number of equal-Morgan strata targeting `LINKER_TARGET_SPACING_MORGANS` (`0.00025` M = `0.025` cM) with exact chromosome-mirror symmetry (falling back to mirror-safe symmetric uniform stride without coldspot capping when no map or zero fallback rate applies). Keep the model inputs separate from the join objective and from released hard calls. Proxy reduction is a proposal device, not replacement scientific evidence. The linker reads the centred view without the [read-sharing correction](#read-sharing) (the neutral view, at the batch's samples and its proxy sites); the join objective reads the corrected scoring view.

Implementation: [science/assembly/linker/emissions.py](../../haplotype_reconstruction/science/assembly/linker/emissions.py), [science/assembly/linker/proxies.py](../../haplotype_reconstruction/science/assembly/linker/proxies.py), [science/assembly/linker/em.py](../../haplotype_reconstruction/science/assembly/linker/em.py).

Parameters by name: `max_sites`, `endpoint_anchors`, `coldspot_cap`, `LINKER_TARGET_SPACING_MORGANS`, `linker`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S E C + E K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj06"></a>
## aj06 Linker within-block scan (exact independent diploid $(T \otimes T)$ copying chain x error-tract CTMC)

Scan the exact independent diploid Li-Stephens copying model with its continuous-distance error-tract process. Across genetic distance $d$ Morgans between adjacent emission sites at haploid reset rate $r =$ `COPYING_RATE` ($\rho = -\mathrm{expm1}(-r d)$, $s = e^{-r d}$, $u = \rho / K$), each homologue transitions by $T = (1 - \rho)I + (\rho / K)\mathbf{1}\mathbf{1}^\top$, and the exact diploid transition $(T \otimes T) v$ is evaluated on unordered pairs $(a \le b)$ in $O(K^2)$ time and $O(K)$ scratch with strictly non-negative additions ($c_0 v[a, b] + c_1 (R[a] + R[b]) + c_2 S$, where $c_0 = s^2$, $c_1 = s u$, $c_2 = u^2$, $R[a] = \sum_b v[a, b]$, $S = \sum_a R[a]$), with exact adjoint backward scan and no one-switch truncation. The tract is the run's shared tract process ([the unexplained copy](observation.md#ux01)): share `TRACT_SHARE` of a copy's length, mean length `TRACT_LENGTH_BP`. Use the scaled route when its numerical guards hold, otherwise rescore the same model in log space. A constant finite prior may use the declared offset shortcut. Numerical fallback does not truncate candidate states.

Implementation: [science/assembly/linker/scan.py](../../haplotype_reconstruction/science/assembly/linker/scan.py).

Parameters by name: `error_fraction`, `error_tract_bp`, `COPYING_RATE`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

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

Test same-count admissibility on the slot-level edit witness before deduplicating target panels: every changed path keeps a private cell and the panel's paths stay distinct. A path close to another (a few differing sites) stays admissible; the count rule decides it on the sequence those sites carry (aj30). Seed refits use their explicit exemption. Require a gain strictly above the named improvement tolerance; equality is not improvement. A canonical target alone cannot prove that its generating edit was admissible.

Implementation: [science/assembly/join/diagnostics.py](../../haplotype_reconstruction/science/assembly/join/diagnostics.py), [science/assembly/join/moves.py](../../haplotype_reconstruction/science/assembly/join/moves.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: none. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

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

Compute exclusion forwards and two-region upper bounds, including pair-segment bounds. These programmes charge one penalty per change of the unordered pair, whether one homologue changes or both, because a state-independent charge lets one forward pass serve every exclusion. The join score charges each homologue, so every value they give is at least the score it bounds. Exact removals V_s(P minus f) are scored separately: a sample whose best path never copies f keeps V_s(P), the others are rescored without f. Apply the named exclusion margin when deciding which moves or samples need exact work. A bound must certify its skip; unresolved margins continue to exact scoring rather than become implicit zero gains.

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

For a pure mosaic with positive path code, every bootstrap replicate has negative joint margin because the sequence gain is zero. Skip the draws, mark `bootstrap_status = skipped_pure_mosaic` and leave the interval unavailable. The point margin remains in its own field.

Compute all removal scores, prefer paths lacking their own sequence (no private cell) when present, and select the least-cost death using likelihood, negative linkage and content ties. Pure cleanup uses its explicit point rule (q = 0); otherwise evaluate the sequence-shadow family under the path-code rule (aj30) at K = the panel's size. Births are screened by their per-sample upper bounds u (u >= d >= q) through the rule's necessary condition sum u - S t_K > C_K (K = the larger panel's size), then scored exactly. Record count ambiguity and update cycle state on deletion.

Implementation: [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py), [science/assembly/join/diagnostics.py](../../haplotype_reconstruction/science/assembly/join/diagnostics.py).

Parameters by name: `shadow_combinations`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(shadow_combinations S m K²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj22"></a>
## aj22 Count step: births (novelty, bound screen, best-first exact, winner, trap indicators, birth memo)

Enumerate distinct novel pool paths, bound per-sample birth gains and keep a path only if its bounded total gain, less the start terms, can pay the founder code of the larger count ([aj30](#aj30)). Retain pure-mosaic trap indicators separately; the bounds nominate them, and one must pass on exact scores before duplicate-seed refits start. A nominated path is scored from its loosest sample bound down and dropped as soon as its scored gains plus its remaining bounds cannot pass. Score passing novel paths best-first, select a winner under the count/likelihood rules and lazily resolve its reported bootstrap band.

Implementation: [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py).

Parameters by name: `WIDE_CLASS_QUANTA`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(shadow_combinations S m K²) when the complete shadow family is evaluated.

<a id="aj23"></a>
## aj23 Duplicate-seed births (seed choice, concurrent refits, settle, acceptance)

When the ordinary birth search has no accepted birth and supplies a chimera indicator, duplicate every selected founder. Refit every seed copy with restricted slot moves, settle pure-path cleanup/death tests, then compare surviving improvements. A settled panel with more paths than the incumbent is a birth, whichever route proposed it: the settle step tests it only against its own deletions, which is not the incumbent once the refit has moved other paths, so it must also pass the total test of [aj30](#aj30) against the incumbent, with the code and start terms summed over every path it adds (sum_s [V_s(Q) - V_s(P)] > sum over the added sizes k of (S t_k + C_k)). The seed's record carries that test (`incumbent_test`; its `survives` field stays the settle step's own verdict). The sequence test of [aj30](#aj30) is not applied on this route: a seed refit re-links the incumbent's own rows, so its new paths seldom hold a cell the incumbent lacks, and the same re-linking both restores a founder that a smaller panel had covered with joined rows and creates pairs of recombinant paths that stand in for one. No statistic of the join separates the two, so on this route switch savings can add a path that owns no sequence; the incumbent test only requires that the savings pay the path's code. Preserve survivor alternatives and revisit checks; acceptance can be a count birth or same-count seed swap. Seed admission is not restricted by indicator gains or coverer ranks. Endpoint selection, tie census kinds, symmetric nulls, bootstrap streams and shadow families retain their existing rules.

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

A count backstop stays in effect through later sweeps, so a replay cannot consume its alternative family as certified. A freeze caused solely by a biological cycle remains distinct.

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Apply sweep, count and pool backstops at their declared points; a count backstop freezes births/seed swaps while deaths continue. Run the final death-test census only on the specified terminal branches. A backstop stop is uncertified and must not be labelled exhaustive convergence.

The sweep and count backstops grow with the logarithm of the panel size, not linearly. With h = ceil(log2(max(2, n))) for n the largest row count among the batch's input blocks, the search stops after 24 + 12 h cumulative sweeps over all its phases, births and seed swaps freeze after 8 + 4 h count changes (count decisions plus seed swaps), and duplicate-seed steps stop after 8. For 30 rows h is 5, which gives 84 sweeps, 28 count changes and 8 seed steps. The [assembly parameters](../reference/parameters.md) give the base, scale and seed limit.

Implementation: [science/assembly/count_rule/parameters.py](../../haplotype_reconstruction/science/assembly/count_rule/parameters.py), [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py), [science/assembly/join/diagnostics.py](../../haplotype_reconstruction/science/assembly/join/diagnostics.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py).

Parameters by name: `POOL_EXTENDED_DOUBLINGS`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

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
## aj30 Founder path code (shared count rule)

A count decision compares a larger panel X+ (K founders) with X- (K - 1) through per-sample scores (the join's V_s, refinement's F_s) over the S informative samples, d_s = F_s(X+) - F_s(X-). The rule is the two-part code (the MAP-path form of the marginal likelihood) that discovery and local selection use for their founder counts:

score(X) = sum_s [F_s(X) + log P_start(K)] + log P(X | K) + log P(K).

- A founder is a path through the span's prepared rows, one row per block chosen uniformly among the block's R_b rows (their alleles are coded where they were discovered). Its path code is sum_b log R_b, paid once per span: the components of a level tile the contig, so a founder that survives every level pays its contig's code once. The panel is an unordered set: log P(X | K) = log K! - K sum_b log R_b.
- P(K) = 1 / (K (K + 1)), discovery's K prior.
- P_start(K) = 1 / K^2: a sample's two chromosome copies start independently, each uniform over the founders. The join and founder refinement charge this one start term (only the start term is shared: join scores carry no stay terms and price a switch at the K of the blocks, refinement's carry both at the panel's K). Join scores start every sample free, so it enters there (`t_K = 2 log(K / (K - 1))`); founder refinement's per-sample objective `F_s` already includes the start prior through `map_normalisers`, so refinement uses `t_K = 0` (`include_start=False`). Switches keep the objectives' own switch cost.

So X+ wins iff sum_s (d_s - t_K) > C_K, with t_K = 2 log(K / (K - 1)) in joins (0 in refinement, whose F_s already holds it) and C_K = sum_b log R_b - log(K (K - 1) / (K + 1)) (nats). The sequence part q_s = F_s(X+) - F_s(X+^sigma) must pay C_K by itself (X+^sigma has K founders, so no start term): a founder owns sequence, and switch savings alone never justify one, except on the duplicate-seed route of the join ([aj23](#aj23)). Strict inequalities. No sample-count requirement is imposed: in a cross a founder segment transmitted to few offspring is real, and the code reads row counts only, so a founder with few carriers is kept when their evidence exceeds its code, whatever the span's site count. A decision resting on one or two samples is flagged by the bootstrap band (aj31); the leave-one-sample-out margins (first maximum removed, with its start term) are reported. The terms shrink with K (finite to K = 30, O(S) per test). Margins and bands are in nats. A larger panel is kept or added only when it passes the founder gate ([aj37](#aj37)): its carriers' non-dropout evidence beyond a shared copying-model mosaic of the other rows must pay the same code, so a recombinant or hemizygous-deletion shadow of the other rows is not added or kept.

Implementation: [science/assembly/count_rule/__init__.py](../../haplotype_reconstruction/science/assembly/count_rule/__init__.py), [science/assembly/count_rule/criterion.py](../../haplotype_reconstruction/science/assembly/count_rule/criterion.py), [science/assembly/count_rule/parameters.py](../../haplotype_reconstruction/science/assembly/count_rule/parameters.py).

Parameters by name: `TOP_SAMPLES` (diagnostic). The rule has no tuned constant. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(S); O(S log S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj31"></a>
## aj31 Bootstrap ambiguity band (seed key, draws, shadow family, lazy resolution)

Derive the bootstrap stream from its named content key and retain the exact generator/draw schedule. The key holds the decision's kind, its panel size and a digest of the span's layout (per site: the block's rows and sites and the number of rows that call it, read from whichever end sorts first). It holds no coordinate, reading direction, row index or REF/ALT label, so a mirrored chromosome or relabelled alleles draw the same resamples. Decisions on spans of identical layout share resampled sample indices; each still reads its own scores. Share draws across a shadow family and reuse identical shadow vectors. Resolve bands lazily for reported count decisions only; cache timing cannot change which scientific test is reported.

Implementation: [science/assembly/count_rule/criterion.py](../../haplotype_reconstruction/science/assembly/count_rule/criterion.py).

Parameters by name: `bootstrap_resamples`, `bootstrap_level`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(R S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj32"></a>
## aj32 Row geometry (private cells, nearest rows, novelty)

Compute integer row distances, private cells, nearest-row choices and novelty (a path owns a private cell) with declared content ties. A path near-identical to another is novel: its few differing sites carry its sequence part q, which must pay its code (aj30). Cache only exact geometry keyed by its complete dependencies. Geometry constrains proposals and shadows; it does not itself release an allele.

Implementation: [science/assembly/count_rule/geometry.py](../../haplotype_reconstruction/science/assembly/count_rule/geometry.py), [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py).

Parameters by name: none. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(L_b); O(B); O(K^2 B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj33"></a>
## aj33 Shared sequence-shadow family decision

Construct the complete sequence-shadow choice product when it fits the budget and the total test passes; otherwise evaluate only the declared incumbent shadow and mark completeness honestly. Reduce decisions in the specified reject/margin order. Both join and refinement use this rule. The conventional incumbent follows RowGeometry.reverse (lowest nearest row normally, highest under reversal). Only a passing total with budget overflow is count_unverified. Opposed evaluated verdicts withhold without forcing bootstrap ambiguity. The published shadow prior is `smaller_k+nearest_shadow`. Scores and diagnostic arrays follow canonical Cartesian order; exact ties in (accept_larger, margin, sequence LOSO margin) select the first canonical member normally and the last under reversal. Strictly smaller decision keys always take precedence. Verification depends on enumeration admission alone.

Implementation: [science/assembly/count_rule/shadow_family.py](../../haplotype_reconstruction/science/assembly/count_rule/shadow_family.py), [science/assembly/count_rule/geometry.py](../../haplotype_reconstruction/science/assembly/count_rule/geometry.py), [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py), [science/assembly/refinement/count.py](../../haplotype_reconstruction/science/assembly/refinement/count.py).

Parameters by name: `shadow_combinations`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(shadow_combinations S m K²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj34"></a>
## aj34 Count-rule bound tests used by founder refinement

Apply the shared strict total and sequence count bounds to refinement candidates before expensive refits. A bound can certify acceptance/rejection only under its stated operands; unresolved intervals continue to the exact criterion. Use the same path-code terms (`C_K` with `t_K = 0` at the round's `K`, since `F_s` carries the start normaliser) as the refinement count rule.

Implementation: [science/assembly/count_rule/criterion.py](../../haplotype_reconstruction/science/assembly/count_rule/criterion.py).

Parameters by name: `tolerance`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(shadow_combinations S m K²) for the bounded family scoring route.

<a id="aj36"></a>
## aj36 Join record key and schema (joins/<digest>)

Final assembly keeps reducing linked components until its stopping rule is met. With B prepared blocks, each level touches the full L-site input before proxy thinning and refinement. The approved complexity exception for exact assembly is O(L log B) across reducing levels at fixed batch width. The one- and two-level context assemblies have bounded depth. Within one level the ordered refined and unrefined level-one contexts are merged into the component spans by two linear scans. For read-sharing identities, scan in both directions only as far as each sample's first and last informative objective sites.

Bind the complete join input and parameter closure into a content digest, publish one checked result and reuse it only on exact derivation agreement. Keep level-plan spans and diagnostic census labels separate from scientific identity. Physical record location and cache object identity do not choose the search path.

Implementation: [stages/assembly/records.py](../../haplotype_reconstruction/stages/assembly/records.py), [science/assembly/hierarchy/batch.py](../../haplotype_reconstruction/science/assembly/hierarchy/batch.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(sites x K). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="aj37"></a>
## aj37 Founder gate (count rule)

The tie convention orders paths first by their individual allele-swap and reversal orbits. Ties use a common orientation chosen over the entire panel. Equal call patterns are distinguished by which uncalled alleles they share with other rows, including the explicit comparison panel. If several orientations leave the same canonical panel with different row orders, average the resulting residual evidence and switch costs. Identical copies and copies differing only in private unknown labels share their evidence equally, including in a single-row query. These conventions affect exactly tied carrier assignments.

A count decision compares a larger panel X+ (K1 = K + 1 rows) with a smaller one. The path-code test ([aj30](#aj30)) sums per-sample gains d_s that mix three things: genuine sequence novelty of a distinct biological founder, copying-chain switches saved by a pedigree recombinant (one-switch or multi-switch mosaic of the other rows), and hemizygous-deletion or reference-bias allelic-dropout shadows (where losing reads from an existing founder a in carrier (a, p) makes the carrier appear homozygous (p, p)). Summed over carriers, both recombinants and allelic-dropout shadows can pay any fixed code without being biological founders. Before the path-code test may keep or add X+, X+ must pass the founder gate; the gate is asked only when the path-code test would keep X+, and a larger panel it refuses is withheld (the smaller panel stands without ambiguity).

The gate is asked of every count decision at every level, level one to the whole contig: join births (the extra row r is the added path; a birth's gated decision is the one its panel's birth memo keeps), join deaths of the shadow family and of the final census (r is the death tested; a pure mosaic without a private cell is deleted by the path-code test and never reaches the gate), and refinement deletion probes (r is the reported death-class member). Each decision supplies the rows of X+ (K rows), r, the alternative rows A and the decision's path-code threshold C_K = sum_b log R_b - log(K (K - 1) / (K + 1)), the description length of r as a path through the span's prepared rows ([aj30](#aj30)). A is the decision's smaller panel: X+ without r in a join, or the refit panel Y whose scores the probe compared in refinement. Because a refinement refit can re-link rows to absorb r's material while fragmenting a dropped founder across several rows of X+, refinement matches each row of Y to at most one identical row of X+ and evaluates every remaining absent row of X+ against Y (or r alone if no row is absent). X+ passes refinement's gate when the residual evidence summed over the absent rows exceeds C_K, the residuals entering with their signs (`sum_r G_free(r | Y) > C_K`): a negative allelic-dropout shadow row cannot hide behind positive rows. When that sum does not pay the code, X+ still passes if Y re-links rows (at least two absent rows), every row of X+ passes the self-gate against its own siblings (`min_r G_free(r | X+ without r) > C_K`, so X+ holds no single-row recombinant or allelic-dropout shadow), and one of two conditions holds: the span is an intermediate level-one component feeding level two, where short-span compression of two founders into joined rows of Y must not drop a founder before wider spans see it; or, on wider spans (level two and above, or a terminal level-one contig), the summed residual plus the mean over the absent rows of their positive one-dimensional mosaic switch costs exceeds C_K (`sum_r G_free(r | Y) + mean_r max(0, sw1(r | Y)) > C_K`). In this second case neither panel owns sequence the other lacks: the absent rows of each are mosaics of the other's rows. The two truths that produce it, a true panel that a smaller refit covers with joined rows and a panel whose extra rows are recombinants of its founders, are not separated by any statistic of the gate, and the switch-cost condition is a guard whose answer depends on the span's length through C_K: it refuses recombinant rows on long spans and also true panels there. The refinement's optimistic deletion bound, which proves a round's keep over every row at once, may skip a round only if every row of the panel passes against the remaining rows under the bound's own threshold. What a skipped round proves is the first condition and the self-gate, not the switch-cost condition, so on wider spans a skipped round can keep a panel that the evaluated round would have refused (in known-truth fixtures 35 of 1,944 rounds, the skipped answer the true one each time; in replayed pipeline components none of 275).

Founder-novelty statistic. Over the span's objective sites (kept sites with a called prepared row, as founder refinement's objective F reads them, [RC01](refinement.md#rc01)) and for the decision's scored samples (the batch's informative samples `task.samples` in joins; the scoring view in refinement):

1. pi+_s is s's maximum-path diplotype under X+ by F's own recurrence over the unordered row pairs: robust pair-code emissions e (the centred log evidence of the pair's code, floored at `CENTRED_FLOOR`) at s's informative sites, and the map's switch cost `log(1 - rho (1 - 1/K)) - log(rho / K)` per changed homologue, `rho = 1 - exp(-H)` over the reset hazards H since s's previous informative site (`reset_rate`, default `DEFAULT_RESET_RATE`, floored at `MAP_PROBABILITY_FLOOR`). Traceback uses checkpoints every `CHECKPOINT_STEP` informative sites so worker memory stays bounded up to K = 30 and long contigs.
2. Hemizygous-deletion / allelic-dropout null emission `e_null(s, f, x)` for each carrier s of r with partner p at site f and each candidate row x of A:
   - When `p != r` and `r_f`, `x_f`, `p_f` are all called with `r_f != x_f` and `r_f == p_f` (so x predicts a heterozygote while r predicts homozygosity for partner p's allele, the signature of a hemizygous deletion or allelic dropout on x), these carriers are pooled at the site before one maximum is taken, `max(sum_s e_s(r, p), sum_s e_s(x, p))`, not a sum of per-carrier maxima: a site where every such carrier shows dropout earns at most zero, partial dropout with heterozygous reads counts against r, and read noise on a genuine founder cancels across carriers.
   - Otherwise (heterozygosity-explaining sites `r_f != p_f` where `x_f == p_f`, homozygous `(r, r)` sites comparing opposite homozygotes, agreed sites and uncalled sites), `e_null(s, f, x) = e_s(x, x if p == r else p)`.
3. Dual shared copying-model mosaics `z_data`, `z_seq` in `A^L`: at every covered site f (`N_f > 0` carriers of r in pi+), accumulate `E_r[f] = sum_s e_s(r, p)` and `E_null[x, f] = sum_s e_null(s, f, x)` in deterministic ascending sample order. Fit two S-invariant shared row-level mosaics with the map's per-homologue switch cost `c(rho_f, K_a) = log(1 - rho_f (1 - 1/K_a)) - log(rho_f / K_a)` (`K_a = |A|`):
   - `z_data`: 1-D Viterbi over covered sites on the per-carrier mean emissions `E_null[x, f] / N_f`.
   - `z_seq` (whenever r has at least one kept called site): single-copy haplotype-sequence copying mosaic matching r's coded allele against `alternative[x, f]` over all covered or kept-called sites using `SEQUENCE_MISMATCH_RATE` (`e = 0.12`), charging `0` only when the two codes are identical (agreeing called alleles, or the same unknown label in both rows), the mismatch penalty `ln((1 - e) / e)` on a called disagreement, and the unknown penalty `ln(2 (1 - e))` whenever the codes differ and either is unknown, including an uncalled r against a called `x`. Solved over the lexicographic additive pair `(dp_seq, dp_data)` where `dp_data` accumulates `E_null[x, f]` on covered sites (`0` on uncovered kept-called sites), breaking discrete sequence ties within `_SEQ_TIE_TOL * (1 + scale)` (`1e-11`) by higher cohort data support in a two-pass row-order-invariant selection. This catches short exact recombinant tails above the `SEQUENCE_MISMATCH_RATE` (`0.12`, ~6 differing called SNPs at typical map switch costs) statistical distinguishability floor whose per-carrier mean data contrast falls below `c(rho_f, K_a)`, without overfitting isolated or small clustered private SNPs at large K.
4. Residual non-dropout sequence evidence `G_free = sum_{f: N_f > 0} [E_r[f] - E_null[z_f, f]]`, and covered-site mosaic switch cost `sw1 = sum_{covered switches j of z} c(rho_j, K_a)` (counted once for the shared mosaic, independent of carrier count `N_f`, projecting `z_seq` onto covered-to-covered state transitions). Both `z_data` and `z_seq` are scored on the cohort data over covered sites, and the mosaic yielding the strictly smaller `G_free` (breaking exact ties by smaller covered-site `sw1`) is selected. Any exact one-switch or multi-switch recombinant of A whose segments exceed the `SEQUENCE_MISMATCH_RATE` (`0.12`, ~6 differing called SNPs) statistical distinguishability floor of `z_seq` (or whose per-carrier mean data contrast pays `c(rho_f, K_a)` in `z_data`) gives `G_free ~ 0 << C_K`; sub-floor ultra-short recombinant segments remain inside the large-K birthday-paradox floor against private-SNP clusters and, when shared by many carriers, can still yield `G_free > C_K` because `G_free` sums across carriers while `z_data` averages per carrier. Any allelic-dropout shadow of a row of A gives `G_free <= 0` and `sw1 = 0`, and a genuine biological founder yields heterozygote-over-homozygote and opposite-homozygote evidence across its carriers that grows with depth.

Rule. Against an unrefitted subset `A = X+ without r` (joins and the refinement self-gate), r is a founder iff `G_free > C_K` (strictly). Against a refit smaller panel Y in refinement, X+ passes iff `sum_r max(0, G_free(r | Y)) > C_K`, or `len(absent) >= 2`, `min_r G_free(r | X+ without r) > C_K`, and either the span is an intermediate level-one component feeding level two or `sum_r max(0, G_free(r | Y) + sw1(r | Y)) > C_K`. A row with no informative carrier has `G_free = sw1 = 0` and is never kept.

REF/ALT: swapping the alleles maps p0 to p2 and every called allele a to 1 - a, so every pair code reads the swapped evidence of its mirror code, `r_f == p_f` and `r_f != x_f` are invariant, and every `e_r`, `e_null`, sequence match/mismatch emission, `z_data`, `z_seq`, `G_free` and `sw1` is unchanged. Depth enters only through the evidence, so the rule scales naturally with coverage. Aside from `SEQUENCE_MISMATCH_RATE`, `CENTRED_FLOOR`, `DEFAULT_RESET_RATE`, `MAP_PROBABILITY_FLOOR` and the path code are the run's own. A span without a genetic map or evidence (unit fixtures of other machinery) runs the path-code test alone.

Implementation: [science/assembly/count_rule/founder_gate.py](../../haplotype_reconstruction/science/assembly/count_rule/founder_gate.py), [science/assembly/join/count_step.py](../../haplotype_reconstruction/science/assembly/join/count_step.py), [science/assembly/join/search.py](../../haplotype_reconstruction/science/assembly/join/search.py), [science/assembly/hierarchy/batch.py](../../haplotype_reconstruction/science/assembly/hierarchy/batch.py), [science/assembly/refinement/count.py](../../haplotype_reconstruction/science/assembly/refinement/count.py), [science/assembly/refinement/run.py](../../haplotype_reconstruction/science/assembly/refinement/run.py), [stages/assembly/refinement.py](../../haplotype_reconstruction/stages/assembly/refinement.py), [stages/assembly/final.py](../../haplotype_reconstruction/stages/assembly/final.py).

Parameters by name: `SEQUENCE_MISMATCH_RATE`, `CENTRED_FLOOR`, `DEFAULT_RESET_RATE`, `MAP_PROBABILITY_FLOOR`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: pi+ is O(S n K^2 / 2) per pass over S samples and n informative sites, the order of one evaluation of F on X+; join births and stripped join deaths evaluate only the focal row in one pass, while panel-wide calls (unstripped join deaths, deletion-bound self-gate and refinement absent-row chunks) run in `ceil(T / strip_size)` passes (one pass whenever `T <= strip_size`, at most O(S n K^3) when stripped at large K and L). Accumulation is O(S n K_a) and the shared mosaic Viterbi is O(L K_a) per tested row. Only decisions the path-code test accepts run the gate, concurrent callers share an internal lock and cache, and results are cached per span, panel and alternative. Memory: checkpointed per-worker traceback (`CHECKPOINT_STEP` stride) plus capped sample-batch (`_BATCH_BUF_BUDGET`) and accumulation-strip (`_ACCUM_BUDGET_BYTES`) buffers keep `working_bytes` bounded (monotonic in K and under 1 GiB even at K = 30, L = 10^6 sites and 76 threads); join batch and refinement component memory estimates include it for their threads. Linear in sites, at most cubic in K (K = 30 included).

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

<a id="gap-refit"></a>

Large final and context refits stream selected cavity slices in genomic order. Compute the stationary law and redraw coefficients once. Checkpoint backward boundaries between groups of slabs, reconstruct each group's inner boundaries in reverse, and advance the forward message while emitting selected slices. This visits a sub-bin at most three times. Production stages supply anonymous mapped arrays for outer boundaries, releasing pages after writing and reading each one. For w bins per slab, the scratch file holds at most ⌊(B − 1)/w²⌋ matrices of shape N × (K + 1) × (K + 1), in float64. Working storage has a minimum of one full-cohort forward, backward and output slice plus a sample's kernel scratch, even when a smaller budget is requested.

**Cavity-zipper gap refit:** after the diplotype, site and tail exchanges on each final component (and inside multi-block local-selection context refits), an ordered-pair bin cavity HMM over K founders plus the cohort-law background state identifies blocks where an established founder (expected cavity carrier mass at least `GAP_REFIT_ESTABLISHED_CARRIERS` on at least one kept block) holds a wrong duplicated placeholder or contiguous chimeric stretch. Any prepared block whose own Morgan span exceeds `GAP_REFIT_CAVITY_MAX_BIN_MORGANS` (`0.005` M = `0.50` cM; `cavity_max_bin_morgans`) is partitioned symmetrically into equal-Morgan cavity sub-bins (`build_cavity_subbins`, with a dedicated mirror-symmetric midpoint slot for exact-midpoint sites when the sub-bin count is even and empty intervals omitted), while blocks within `0.50` cM remain single bins; adjacent sub-bin transitions use endpoint-midpoint Morgan gaps (`endpoint_midpoint_intervals`). Baseline sub-bin log emissions and exact panel-mean uncalled (`code = 2`) emissions are computed in one pass so cavity log-likelihood differences (`delta_own`) carry zero background-magnet bias. Cavity weights (`_carrier_weights_lanes`) keep each sample's raw log emissions untouched during the linear forward-backward pass and fall back per sample with zero extra workspace RAM to exact log-space forward-backward (`_redraw_forward_log`, `_redraw_backward_log`) whenever any linear normalisation sum underflows to $\le$ `_MIN_NORMAL` (`sys.float_info.min`) or becomes non-finite, or any transition edge has tiny or zero redraw floor ($r \cdot \min_{\pi_i > 0} \pi_i <$ `_MIN_EDGE_FLOOR` $= 10^{-50}$). Bins joined by edges of exactly zero genetic distance share one hidden state, so `_carrier_weights_lanes` first merges each such run into one bin (summed log emissions), runs the merged chain through the same linear pass, and rebuilds every bin's cavity from its run's in the log domain (the run's cavity plus the log emissions of the run's other bins, normalised; every bin of a run has the run's posterior and background count): the weights are those of the log-space recurrences over the unmerged chain at close to the linear cost, and a zero-distance edge alone does not send a component's samples to log space. A sample that needs log space on the merged chain is redone on the unmerged chain; the streamed pass and the whole-block rescue engine keep the log-space route for chains with such edges. Starting from all duplicated blocks (`mult >= 2`) so genuine multi-carrier owners and true IBD blocks restore immediately on the first iteration (`delta_own >> 0`), frontier expansion keeps masking decisions strictly at whole-block granularity (aggregating sub-bin carrier mass by site-weighted mean and summing `delta_own` and `delta_mix` over each block's sub-bins so duplicate rows never self-leak across sub-bins inside a duplicated block), bounded by the Morgan-scaled iteration budget `zipper_iteration_budget` (`ceil(GAP_REFIT_ZIPPER_REACH_MORGANS / median_block_morgans)` at `0.05` M = `5.0` cM clamped to `[GAP_REFIT_ZIPPER_MIN_ITERATIONS, GAP_REFIT_ZIPPER_MAX_ITERATIONS] = [10, 40]`, falling back to `40` on 0 cM coldspots, with optional explicit `max_iterations` override and exact mask-digest cycle breaking). A candidate cell of an established founder is unmasked when its `delta_own < -GAP_REFIT_UNMASK_LOG_ODDS` (where `GAP_REFIT_UNMASK_LOG_ODDS` equals `RELEASE_LOG_ODDS`) together with a negative within-block recombination mixture log Bayes factor (`delta_mix < 0`, bounding each ordered-pair carrier's negative contribution at `log(rho_b)` using each sub-bin's own Morgan span `rho_b = clip(1 - exp(-rate * span_b), 1e-6, 0.5)` so flanking gaps never distort `rho_b` and minority within-block recombinant carriers never outvote intact matching carriers), or when its duplicated cell carries mass below `GAP_REFIT_ZERO_CARRIER_MASS`. When duplicated cells remain unmasked after frontier convergence (`u_base & dup`), a post-convergence whole-block two-sided symmetrized excess-mass rescue pass (`_cavity_block_rescue_lanes`, `_allele_class_ids`) restores trapped genuine IBD twins and black-hole equivalence classes without losing zero-carrier placeholder removal: it forms the trial mask `u_base & ~dup` (keeping `mult == 1` unmasks intact while jointly restoring duplicate classes), reuses the existing cavity workspace buffer with no third 4D tensor via the same streaming forward-backward recurrence and linear/log-space fallback as `_carrier_weights_lanes` (reducing samples in ascending order across bounded chunks for exact lane-count invariance), and evaluates for each active block `b = [s_0, s_1)` the strictly-left distribution $L = \mathrm{norm}(\mathrm{predicted}[s_0])$, strictly-right distribution $R = \mathrm{norm}(\beta_{s_1 - 1} \odot (\pi\pi^\top))$, and strictly-outside whole-block cavity $C = \mathrm{norm}(\mathrm{predicted}[s_0] \odot \beta_{s_1 - 1})$ (excluding every site in block `b` to eliminate sub-bin self-leakage). Symmetrizing each ordered-pair matrix into $m(i, j) = \frac{1}{2}(M[i, j] + M[j, i])$ defines the per-sample excess carrier mass for founder $r$ against its identical-allele equivalence class $C_b(r)$ as $\max(0, m(r, r) - \max_{t \in C_b(r)\setminus\{r\}} \max(m(t, t), m(t, r))) + 2\sum_{j \ne r} \max(0, m(r, j) - \max_{t \in C_b(r)\setminus\{r\}} m(t, j))$. By the Zero-False-Credit Theorem for symmetrized ordered-pair densities, any exchangeable homozygote $(t, t)$ or symmetric 50/50 split over $C_b(r)$ satisfies $m(r, t) \le m(t, t)$ and therefore contributes exact zero false credit to an absent duplicate $r$, whereas a true diploid $(r, t)$ IBD heterozygote carries $m(t, t) = 0$ and receives full unit credit. A candidate duplicated cell is rescued when its whole-block cavity excess reaches `GAP_REFIT_ESTABLISHED_CARRIERS`, its whole-block $\Delta_{\mathrm{own}}$ and $\Delta_{\mathrm{mix}}$ evaluated strictly from $C$ are both positive, and either both flanks reach `GAP_REFIT_RESCUE_FLANK_EXCESS` (`rescue_flank_excess`) or every member of $C_b(r)$ was unmasked in `u_base` (a black-hole equivalence class, e.g. on a 0 cM coldspot or telomere) with $\max(L_{\mathrm{excess}}, R_{\mathrm{excess}})$ at least `GAP_REFIT_ESTABLISHED_CARRIERS`. Any rescued cells then pass through a bounded rescue-only verification loop (monotone relapse strictly within the rescued set under the standard cavity unmasking test, up to `max(64, 2 * ceil(log2(K)))` rounds; if still relapsing when exhausted, actively relapsing rows fail closed back to `u_base` and remaining rescued rows are re-verified in at most `K` row-level cleanup passes so only relapse-free rescued rows survive). Unmasked cells wipe chimeric alleles to uncalled (`-1`); on each unmasked block only, exact/core site posteriors ([U10](#u10)) are evaluated per sub-bin on the converged cavity weights, and `single_carrier_block_calls` evaluates single-carrier alleles at `GAP_REFIT_POSTERIOR_THRESHOLD` (passing non-multimodality and the shell guard). On subdivided blocks it consumes the 4D sub-binned cavity slice `(N, M_sub, K+1, K+1)`, verifies single-carrier dominance per sub-bin (`GAP_REFIT_SINGLE_CARRIER_MIN_MASS` to `GAP_REFIT_SINGLE_CARRIER_MAX_MASS` total carrier mass, top carrier weight at least `GAP_REFIT_SINGLE_CARRIER_TOP_WEIGHT`), and pools contiguous sub-bin runs sharing the same dominant carrier into the non-dropout log-likelihood ratio (`HET_over_HOM + OPP_HOM`, excluding `HOM_over_HET` allelic-dropout / deletion-shadow sites, over sites with posterior at least `GAP_REFIT_NONDROP_POSTERIOR`) against the replaced assembly row (requiring strictly more than `GAP_REFIT_NONDROP_MIN_LLR`), so short sub-bins retain power while mid-block carrier switches cannot contaminate one another. Inside multi-block local-selection context refits, already-intact single-carrier blocks of established founders passing the same single-carrier dominance gate and strictly positive heterozygous non-dropout LLR against the carrier's partner (or homozygous-over-heterozygous LLR when homozygous) likewise retain single-carrier witnessing across rounds without admitting deletion shadows. Appended prepared rows enter the final exchange record (`donor = -1`) and rebind matching release-alternative families by exact anchors while preserving continuity cuts and content masks. Strictly 0/1 REF/ALT swap equivariant, chromosome-mirror symmetric, row-order invariant, and O(N B_sub (K + 1)^2) in time and memory (`GapRefitParameters`).

Implementation: [science/assembly/alleles/cavity.py](../../haplotype_reconstruction/science/assembly/alleles/cavity.py), [science/assembly/alleles/gap_refit.py](../../haplotype_reconstruction/science/assembly/alleles/gap_refit.py), [stages/assembly/gap_refit.py](../../haplotype_reconstruction/stages/assembly/gap_refit.py), [science/selection/context_refit.py](../../haplotype_reconstruction/science/selection/context_refit.py).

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
