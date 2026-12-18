# Local founder discovery

Block and pilot fits score dosage likelihoods under the [shared observation model](observation.md), with the pilot supplying the outlier rate and the misread probability shared across fits.

Discovery searches binary local founder panels under a known/unknown copying model. Fixed-K fitting and the panel score (the marginal likelihood that chooses the founder count) are separate objectives. The bounded proposal search carries ties and omissions, so a selected panel is not a proof of a global optimum. N is samples, L block sites, K founder rows, B bins and S copying states. All candidate budgets are scientific parameters, independent of execution resources.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

Each block is searched and released on its canonical presentation ([di01](#di01)): every site coded with its cohort-major allele as 0, the sites read in a direction fixed by the evidence, the samples in canonical order. Which allele the input calls REF and in which direction the contig is written therefore do not reach any convention of the search. All founder calls and ALT probabilities return in the input coding and site order.


<a id="di01"></a>
## di01 Block inputs and preparation (genetic-map block partition, informative test, neutral missing cells, canonical sample order, active samples, K ceiling)

Partition each contig's kept sites dynamically on the working genetic map (or the configured genetic map in the observation pilot) into complete non-overlapping `[start, stop)` discovery-block spans covering `[0, L)` from `(positions, genetic_map, site_information, discovery_sites)` using a chromosome-mirror-symmetric two-ended local peeler (`partition_blocks`):

0. **Non-discovery desert pre-split:** pre-split between consecutive discovery sites when the index difference between adjacent discovery sites exceeds `max_total_site_factor * max_sites` (`4 * 800`). The bound applies before padding. Midpoint projection and terminal flanks can extend a published block arbitrarily far beyond its discovery sites.
1. **Hard-desert pre-split and symmetric orphan absorption:** pre-split at any single inter-marker genetic gap wider than `hard_desert_morgans` (`0.05` M = `5.0` cM), then symmetrically absorb any run shorter than `min_sites` (`4`) into whichever adjacent segment has the narrower bounding gap (with symmetric tie handling).
2. **Descending-gap symmetric soft-desert split:** inside each hard-desert-free segment, recursively split at the widest interior genetic gap exceeding `soft_desert_morgans` (`0.02` M = `2.0` cM) when both resulting sides satisfy `min_sites` and cumulative information at least `soft_desert_info_fraction * min_information_nats` (`0.5 * 25.0` nats per active sample), splitting tied widest gaps symmetrically.
3. **Symmetric two-ended local peeling and balanced core splitting:** precompute mirror-dual prefix arrays (`m`, `pref_info`, `idx_fwd` and exact mirrors) so every span and information query is O(1) and bit-symmetric under chromosome reversal. Inside each desert-free segment, peel one block simultaneously from each end in O(log max_sites) via bounded binary search respecting `min_sites` (`4`), `min_information_nats` (`25.0` nats per active sample), `target_morgans` (`0.0025` M = `0.25` cM), `max_sites` (`800`), and `max_total_span = max_total_site_factor * max_sites` without coupling coldspot and hotspot ends. Pure coldspot / below-`min_information_nats` cores split symmetrically into balanced cap-respecting blocks; overlapping or under-powered meeting cores either merge symmetrically under `tail_merge_span_factor` (`1.5`), bisect symmetrically, or trisect symmetrically to eliminate crumb cores while strictly enforcing `max_sites` and `max_total_span`.
4. **O(B log N) symmetric midpoint projection:** map discovery-site boundaries back to `[0, L)` via binary search, assigning intervening non-discovery sites to the nearer block by genetic midpoint (falling back to exact integer physical midpoint on flat 0-cM intervals, with symmetric midpoint tie handling).

Restrict each block to its informative evidence, neutralise unobserved cells, and use the canonical sample axis. Determine active samples and the founder-count ceiling before proposing panels. Blocks without informative evidence produce no inferred panel; sample labels supply no biological information.

**Canonical presentation (allele coding and site direction).** The REF/ALT label of a site and the direction in which a contig is written are not information about the cross, but the bounded search has conventions that would read them: the "low" and "high" dosage of a tied cell ([di13](#di13), [di16](#di16)), the at-half defaults of the population rows, and every content order (founder rows in lexicographic order of their alleles from the first site, panels and seeds by their bytes), which fixes the usage-tie schedules ([di05](#di05), [di06](#di06)), the members admitted from an overlarge tied class ([di02](#di02)) and the label kept between panels of equal science. The search and the release therefore run on a presentation of the block that the evidence determines (`block_presentation`), exactly as they run in the canonical sample order:

- *Cell lean.* For a cell with likelihoods (L0, L1, L2) of any positive scale, the expected ALT-allele fraction under the normalised likelihoods is x = (L1/2 + L2) / (L0 + L1 + L2). Its lean x - 1/2 is computed as (L2 - L0) / (2 ((L0 + L2) + L1)): exchanging the cell's alleles negates it exactly, and an unobserved or allele-symmetric cell has lean exactly 0.
- *Allele coding.* A site's cohort lean is the exactly rounded sum of its cells' leans divided by its observed cells (the cohort ALT fraction minus 1/2). Above the `probability` quantum the input's ALT allele is the cohort-major allele and is coded 0; below minus the quantum the input coding stands. A balanced site (within the quantum) is coded so that the first sample in canonical order whose own lean exceeds the quantum in size, failing that the first sample with any lean, leans to allele 0. A site at which no cell has a lean is the same data in both codings and keeps the contig's supplied coding (the first distinct input nucleotide pair in alphabetical order, `search_alleles_reversed`); the likelihood cannot tell a column there from its complement, and nothing is released at it.
- *Site direction.* The per-site keys (observed cells, size of the summed lean) depend neither on the allele coding nor on the sample order. If their sequence differs from its reverse, the sites are read in the direction whose sequence is lexicographically smaller; if it is a palindrome, the first sample in canonical order whose coded evidence row differs from its mirror image decides, the smaller reading first. Evidence that is its own mirror image keeps the input order. The direction is an arbitrary convention (`discovery.direction`, reversed by the convention-reversal switch, [di29](#di29)); the major allele as 0 is not, since it makes "low" at an unobserved cell the cohort-major homozygote.

The presentation is taken from the likelihoods at face value and applied before the outlier mixing, so every labelling and direction of the same evidence gives the search bit-identical arrays. Exchanging REF and ALT at any subset of sites complements the released alleles at those sites; mirroring the block (sites and the intervals between them reversed) mirrors them; neither changes the founder count, the founder row order, the paths or the ambiguity flags. Calls, ALT probabilities and tied panels return in the input coding and order; founder rows keep the search's order. Local selection and assembly still order their own content in one coding per contig. Cost: O(N L) per block.

Implementation: [science/discovery/blocks.py](../../haplotype_reconstruction/science/discovery/blocks.py), [science/discovery/__init__.py](../../haplotype_reconstruction/science/discovery/__init__.py), [stages/discovery/tasks.py](../../haplotype_reconstruction/stages/discovery/tasks.py), [science/discovery/run.py](../../haplotype_reconstruction/science/discovery/run.py), [science/discovery/presentation.py](../../haplotype_reconstruction/science/discovery/presentation.py), [science/discovery/search.py](../../haplotype_reconstruction/science/discovery/search.py).

Parameters by name: `target_morgans`, `min_information_nats`, `min_sites`, `max_sites`, `hard_desert_morgans`, `soft_desert_morgans`, `soft_desert_info_fraction`, `tail_merge_span_factor`, `max_total_site_factor`, `blocks`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

The evidence preparation costs O(N L). Peeling costs O(B log max_sites) for B blocks. Hard and soft desert operations have additional heap and segment-tree costs in the number of gaps. Admission estimates include full-span arrays of earlier blocks awaiting batch publication. The sample-oriented cost tables are retained for frontier and fractional sweeps. The equivalent site-oriented tables are allocated only if a site-parallel singleton sweep uses them; a one-thread block avoids an additional 40 N L bytes. This changes storage lifetime only, preserving every float64 cost and reduction.

<a id="di02"></a>
## di02 Block tie quanta and class/budget primitives (BlockQuanta, tie_classes, whole_class_cut, improves)

Compute the block scale once and keep its tie quanta fixed throughout search. NLL and sample quanta scale with evidence magnitude; allele-step, improvement and probability policies have their own scales. Admit complete tie classes at budgets, recording omitted classes. A leading class larger than twice its budget admits its first 2 x budget members in the tie convention's order (reversed by `TieSettings.reverse`) and records the rest as `tie_class_at_budget`, so an overlarge leading class never empties such an admission. The size-class budget of the residual clique groups is the exception: it omits an overlarge leading class whole ([di18](#di18)).

Implementation: [science/discovery/search.py](../../haplotype_reconstruction/science/discovery/search.py), [core/ties.py](../../haplotype_reconstruction/core/ties.py), [science/discovery/panel.py](../../haplotype_reconstruction/science/discovery/panel.py).

Parameters by name: `WIDE_CLASS_QUANTA`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L); O(n log n). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di03"></a>
## di03 Fixed-K observation model, decoupled Morgan HMM bins and evidence-only tables

Enumerate unordered known-row pairs, a known row with one unknown copy, then two unknown copies. Known alleles use genotype likelihoods; an unknown copy's allele is drawn from the cohort ([the unexplained copy](observation.md#ux01)): a known allele h beside one unknown copy costs -log((1 - f) GL[h] + f GL[h + 1]) at the cell's cohort ALT frequency f, two unknown copies the cell under the cohort genotype law. Missing cells contribute zero. No cost is capped.

Scientific switching resolution is decoupled from pattern-table storage (Option 4B):

- **Scientific HMM bins (`hmm_bin_layout`):** group consecutive kept block sites sequentially while each bin's genetic span satisfies $\Delta M \le$ `max_bin_morgans` (`0.00025` M = `0.025` cM), omitting empty bins. Bin emissions sum site log-likelihood terms inside each HMM bin independently of marker density.
- **Execution-only pattern chunks (`chunk_layout`):** split each HMM bin into contiguous chunks of width $1 \le w_c \le$ `pattern_chunk_sites` ($\le 8$ sites, default `8`), indexing flat-jagged `uint8` `PatternTables` (at most 256 lazily filled pattern slots per chunk, with zero-build `all_unit` and direct `one_chunk_per_bin` fast paths). Chunking changes storage and contraction work only and has zero scientific effect on emissions or switching costs.

Implementation: [science/discovery/blocks.py](../../haplotype_reconstruction/science/discovery/blocks.py), [science/discovery/api.py](../../haplotype_reconstruction/science/discovery/api.py), [science/discovery/fixed_k/workspace.py](../../haplotype_reconstruction/science/discovery/fixed_k/workspace.py).

Parameters by name: `max_bin_morgans`, `pattern_chunk_sites`, `release`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di04"></a>
## di04 A step (switch-aware max-marginal Viterbi, tie band, category preference, meet summary, RLE membership)

Compute each sample's switch-aware diploid state assignments over the block's Morgan HMM bins using exact $O(B K^2)$ forward-backward max-marginal Viterbi dynamic programming, retain every state whose per-bin max-marginal lies within the inclusive sample tie band $[V^* - \text{tie}, V^*]$, and apply the fixed fewest-unknown-copies category preference at each bin before forming the tied-state meet and run-length-encoded per-bin membership (`BinAssignments`). Category preference is a model rule and is not reversed with arbitrary content conventions.

Implementation: [science/discovery/fixed_k/assign.py](../../haplotype_reconstruction/science/discovery/fixed_k/assign.py), [science/discovery/fixed_k/fit.py](../../haplotype_reconstruction/science/discovery/fixed_k/fit.py), [science/discovery/blocks.py](../../haplotype_reconstruction/science/discovery/blocks.py).

Across each adjacent HMM bin edge $e = (b - 1, b)$ separated by bin-centre genetic distance $\Delta M_e$ on the working map, `edge_penalties` prices a 1-homologue switch at `penalties[e] = PATH_DIVISOR * switch_cost(reset_probability(Delta M_e, COPYING_RATE), K + 1)` under the [copying process](genetic_map.md#cp01) (a copy choosing among the $K$ rows and the unknown copy, times the path divisor), and a simultaneous 2-homologue switch at `2 * penalties[e]`. The prior odds of an unknown copy against one of the $K$ rows are `unknown_entry = PATH_DIVISOR * log((1 - w) / (K w))` at the copy's mass $w$. The decoder charges them as two nonnegative penalties, `add = max(unknown_entry, 0)` and `drop = max(-unknown_entry, 0)`, of which at most one is positive. At bin 0 a state holding $u$ unknown copies pays `u * add + (2 - u) * drop`. A change across edge $e$ that raises the number of unknown copies by $\Delta u$ pays `add * Δu` on top of its switch penalties, and one that lowers it by $\Delta u$ pays `drop * Δu`; an unknown copy that continues through a change of the other copy pays nothing again. While $w < 1/(K + 1)$ the odds are a charge for holding or gaining an unknown copy. Once $w > 1/(K + 1)$ the unknown copy is the likelier label, and the decoder gives no credit for it: gaining an unknown copy is free, losing one costs `|unknown_entry|`, and each known copy pays `|unknown_entry|` at bin 0. Against a signed credit this adds a constant `2 |unknown_entry|` at bin 0 and `|unknown_entry|` for every unit by which the unknown count changes across an edge, so in that regime a change between the unknown copy and a row costs slightly more than the signed odds would make it (at $K = 30$ and $w = 0.05$, `unknown_entry` is $-1.83$ nats against one-homologue switch penalties of 35 to 44 nats for edge reset probabilities of 0.005 to 0.0005). Every transition cost is nonnegative and the backward recurrence is the transpose of the forward one, so the $O(B K^2)$ forward-backward max-marginal recurrence $M[\mathrm{st}, b] = \alpha[\mathrm{st}, b] + \beta[\mathrm{st}, b]$ is exact for either sign of `unknown_entry`. When the smallest one-homologue switch penalty is positive and $(\sum_b \max_{\mathrm{st}} e[\mathrm{st}, b] - \min_e c_1[e]) < V_{\text{const}} - \text{tie}$, a non-switching certificate proves that no switching path can enter the tie band and bypasses the forward-backward pass with identical results; it holds for either sign of `unknown_entry` because no transition cost is negative. Consecutive bins sharing the same winning-category meet pair and tied state set are run-length-encoded into `BinAssignments` (alongside each sample's observed-site-weighted `unknown_float` in $[0, 2]$). Discovery runs before the contig's estimate of $w$ exists ([ux01](observation.md#ux01)) and fits at its start, $w = 1/(2N)$ for a cohort of $N$ samples (one copy among its $2N$ homologues; below $1/(K + 1)$ whenever $2N > K + 1$, so its odds stay a charge); its fits supply the estimate local selection and the painting read. Local selection's bank refits use these fits at that estimate, which can pass $1/(K + 1)$ at large $K$ ($1/31 = 0.032$ at $K = 30$). The observation pilot, which runs before relatedness, partitions and prices its blocks on the configured map; its strict fits use these costs, and its decode, which estimates the outlier rate, charges per-edge copying costs (`edge_penalties / PATH_DIVISOR`) and the unknown copy's odds without the path divisor.

Parameters by name: `max_bin_morgans`, `pattern_chunk_sites`, `COPYING_RATE`, `PATH_DIVISOR`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N K² B) exact forward-backward max-marginal Viterbi on Morgan HMM bins (or O(N K² + N B) when the non-switching certificate triggers); B is set by `max_bin_morgans` and the block's genetic span.

<a id="di05"></a>
## di05 H step (usage order, buckets, RLE fractional evidence, h_step decision, certified sums)

Choose singleton or fractional assignment evidence according to the complete per-bin tied-state set (`BinAssignments`). Visit founders in decreasing expected site-weighted copy-usage order and samples in declared bucket order; update sites independently. Single-segment untied panels take the vectorised whole-block sweep while switching or tied panels run an $O(N L)$ founder-indexed RLE sweep (1-thread or site-tile-parallel, preserving every decision). Retain the current allele inside the allele-step band. When an ordinary sum cannot certify a decision, recompute with the exactly rounded expansion sum before testing.

Implementation: [science/discovery/fixed_k/update.py](../../haplotype_reconstruction/science/discovery/fixed_k/update.py), [science/discovery/fixed_k/fit.py](../../haplotype_reconstruction/science/discovery/fixed_k/fit.py).

Parameters by name: `H_SUM_ERROR_FACTOR`, `H_SUM_ERROR_CUTOFF`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(L x total memberships + K L); O(N L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di06"></a>
## di06 Fit trajectory and complete usage-schedule families

For each ordered start, look up or compute the next transition, enforce the trajectory cap, record usage ties, and stop at a fixed point or a repeated state. A repeated state returns the best state of the cycle, the one with the lowest NLL. States within the NLL quantum of that minimum are tied, and the tie goes to the state whose founder rows, written as allele bytes and sorted, form the smallest byte string (the largest, with rows sorted in descending order, under the reversed tie convention); the order of the visits plays no part. With uncapped costs the two steps descend one objective up to the tie bands, and no repeated state is known (none in 44,000 random small fits), so this is a guard. Complete usage-schedule families are carried; changing row order can change the trajectory and is not a harmless cache key change. Founders of exactly tied usage are visited in ascending row index (the second schedule: descending), and rows are held in lexicographic order of their content. That order is taken in the block's presentation ([di01](#di01)), so it names the same founders in every REF/ALT labelling and direction of the input, and the two schedules visit them in the same two orders.

Implementation: [science/discovery/fixed_k/fit.py](../../haplotype_reconstruction/science/discovery/fixed_k/fit.py).

Parameters by name: `max_iterations`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(iterations N K² B) per trajectory, with named iteration and usage-schedule budgets.

<a id="di07"></a>
## di07 Fit memo, frontier batching and fixed-point certificates

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Memoise only quantities determined by their complete content key. Recompute an evicted transition exactly; batching and cache capacity cannot alter a value. A certificate skips a fit only when the same canonical panel is certified under both usage schedules. Certificate availability changes work, not the fitted endpoint.

Implementation: [science/discovery/fixed_k/workspace.py](../../haplotype_reconstruction/science/discovery/fixed_k/workspace.py), [science/discovery/fixed_k/fit.py](../../haplotype_reconstruction/science/discovery/fixed_k/fit.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Entry-bounded cache storage includes O(N) per-sample arrays per transition plus membership; eviction changes recomputation only.

<a id="di08"></a>
## di08 fit_panels (unique-row starts, synchronized solutions, collapse recursion, families)

Canonicalise distinct-row starts, obtain synchronised and refitted endpoints, and recursively handle row collapse where the entry contract permits it. Deduplicate by panel key, retaining the first result unless another clears the NLL improvement band. The fixed-point flag records an existing certificate, not a new scientific preference.

Implementation: [science/discovery/fixed_k/fit.py](../../haplotype_reconstruction/science/discovery/fixed_k/fit.py).

Parameters by name: `max_iterations`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

The recursive duplicate-row refits share a budget of the larger of 16 and twice the number of distinct starts, with a depth limit of the larger of four and the bit length of K. Ordinary moves and shadow merges report exclusions in discovery status. Candidate-bank scores and short fits report the corresponding budget flag. A soft birth or replacement requires its original target K and cannot use a smaller collapsed endpoint.

<a id="di09"></a>
## di09 Panel canonical form, keys, deduplication and NLL ordering

Canonicalise panels by content, deduplicate exact keys, then order NLL tie classes with founder count and content as secondary keys. Incumbent retention applies to duplicate keys. Reversal affects only the declared arbitrary content convention, not the NLL objective or founder-count preference.

Implementation: [science/discovery/panel.py](../../haplotype_reconstruction/science/discovery/panel.py).

Parameters by name: `SET_COUNT_ROUNDING_FLOOR`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K^2 L); O(n); O(n log n). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di10"></a>
## di10 Panel score (the marginal likelihood: copying-model forward likelihood, K prior, set code)

Score a fitted panel by its marginal likelihood, the criterion of every founder-count decision (model audit, section E): log p(G | H, f) - log K - log(K + 1) - C(H). The likelihood is the copying model of local selection ([shared copying model](../../haplotype_reconstruction/science/shared/copying_model.py): each homologue copies a founder row or the unexplained copy, redraws at the copying rate per Morgan of the working map between the block's sites, emissions from the cells' genotype likelihoods, the unexplained copy's alleles from the cohort law, [ux01](observation.md#ux01)), summed over every copying path by the forward algorithm, over the samples with depth. The founders' copy frequencies f follow local selection's frequency law (one extra count spread uniformly over the founders, [ls05](selection.md#ls05)) on the solution's copy counts, (c_k + 1/K) / (C + 1); the truth check found that the frequency term, with or without a Laplace factor for integrating f, does not change the chosen count. log P(K) = -log K - log(K + 1) is a proper prior over K >= 1. C(H) is the code of the rows as an unordered set drawn from the cohort law (each allele -log f or -log(1 - f) at the block's cohort ALT frequency, minus log K!), an allele no assigned sample observes priced at the cohort's more frequent allele. A founder pays for its alleles once, by their code, and earns the likelihood it adds over every sample.

Known-truth check (lab431, E2; 13 simulated designs, 13,197 discovery blocks of the 4.30 benchmark, re-ranking the counts the 4.30 search represented): this optimum matched the true founder count at least as often as the 4.30 score (held-out cavity predictive plus set code), with a lower or equal mean error, on 12 of the 13 designs (f3c: 61 % against 63 % exact). No alternative led overall: a held-out predictive with a standard-error test led on bc8 and k16b, the same criterion on the max-path likelihood on k16b and sr003. An allele no assigned sample observes is priced at the cohort's more frequent allele (the MAP-allele convention, as in local selection); the code's frequencies are the block's cohort ALT frequencies over every sample row, the vector local selection reads. The release benchmark carries the check of the whole search, the bank and the downstream stages.

Implementation: [science/discovery/marginal.py](../../haplotype_reconstruction/science/discovery/marginal.py), [science/discovery/search.py](../../haplotype_reconstruction/science/discovery/search.py), [science/shared/copying_model.py](../../haplotype_reconstruction/science/shared/copying_model.py).

Parameters by name: `COPYING_RATE` (the unexplained copy's mass is discovery's start, 1/(2N): [di04](#di04)). Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L S²) per scored panel (one forward pass, S = K + 1 copying states), independent candidates in parallel.

<a id="di11"></a>
## di11 Level-wise HDBSCAN*

Build the level-wise density hierarchy with equal edge weights merged simultaneously. Accumulate stability with exactly rounded sums and apply the excess-of-mass selection. Internal cluster numbering has no biological meaning; too few points produce noise rather than a fabricated cluster.

Implementation: [science/discovery/residual_births.py](../../haplotype_reconstruction/science/discovery/residual_births.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(n^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di12"></a>
## di12 Bounded landmark geometry (bounded landmarks)

Select landmark classes under the declared whole-class limit, build bounded proposal geometry, and lift the resulting groups. Omitted landmark classes are recorded; other starts remain available. Fitting, scoring and release still use all observations. The bounded geometry can miss a proposal that dense geometry would find.

Implementation: [science/discovery/landmarks.py](../../haplotype_reconstruction/science/discovery/landmarks.py).

Parameters by name: `landmark_budget`, `seed_landmark_budget`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(R L log R + A R log R + R A ceil(L/64)); O(R A). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di13"></a>
## di13 K = 1 initial starts

Rank initial clusters by size, admit whole size classes, then use the decisive-sample fallback. Cluster and population rows harden the mean of the cells' normalised ALT fractions ([di01](#di01): the search's likelihoods are outlier-mixed and do not sum to 1); within the `probability` quantum of 1/2 the population row decides, and a population fraction in the quantum yields both coherent hardenings. Alleles are those of the block's presentation, so allele 0, "low" at a tied cell and the at-half default are the cohort-major allele of each site, never the input's REF label. Fit the admitted starts and retain whole NLL classes. A seed or start class larger than twice its budget admits its first twice-budget members in the tie convention's order and records the rest as `tie_class_at_budget` (a search limit), so an overflow never leaves the block unresolved; do not substitute an unscored population row.

Implementation: [science/discovery/moves.py](../../haplotype_reconstruction/science/discovery/moves.py).

Parameters by name: `data_seed_count`, `seed_min_cluster_size`, `data_start_beam_width`, `seed_landmark_budget`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N_a^2 L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di14"></a>
## di14 Death moves

Consider deleting each founder row. Above twice the larger of `DEATH_PRESCREEN_WIDTH` and `death_screen_width`, first screen the deletions together. For each sample and deletion, compare the best surviving constant path with the full-panel emission upper bound less the smallest switch penalty at K−1. When no switch can enter the tie band, use that constant cost. Otherwise use its midpoint with the best zero-switch-penalty cost across bins. The constant and binwise terms use K−1 entry costs. A shadow-merge screen uses the same rule. Rank the surviving fixed-row assignment-only NLLs within K and admit the leading whole classes under `death_screen_width`, extending a straddling class through twice that width. Refit admitted starts with both usage schedules. Return admitted starts in their original order before the death/gauge family budget. This predictive screen defines the searched neighbourhood; it is not a bound on a converged endpoint.

Implementation: [science/discovery/moves.py](../../haplotype_reconstruction/science/discovery/moves.py).

Parameters by name: `death_screen_width`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

The simultaneous screen costs O(N B K²) per parent for B bins, plus a fixed-width set of assignment scores and admitted full fits costing O(I N L K²) for iteration bound I.

<a id="di15"></a>
## di15 Gauge rewires and death/gauge family admission

Generate gauge rewires, deduplicate each death/gauge start bucket by content, and admit deaths first under the complete-class proposal budget. Use one heuristic cut search at every K and record its use. Keep at most eight times `max_cut_ties` cuts (32 by default): the canonical prefix of the complete found family at its best found weight. Record any truncation as `tie_class_truncated`, cause `gauge_tie_class_truncated`, so it sets search limits and `search_incomplete` and prevents a generated-neighbourhood certificate. Its count is exact for the found family and a lower bound on all cuts at that weight; it does not count certified global maximum cuts. The scope states the weight and retained count. This cut budget is separate from the later whole-class death/gauge start budget. Before the death/gauge family budget, screen deduplicated gauge starts by fixed-row NLL at `gauge_screen_width`, independently of deaths and independently within each K. Keep whole NLL classes through twice the screen width and restore input order for the refit. Record exclusions as `gauge_screen_ranked_truncation`; corresponding death exclusions use `death_screen_ranked_truncation`. These are deliberate ranked-neighbourhood decisions, including omission of an overlarge straddling class after admitted classes, and do not claim an exhaustive fitted neighbourhood. When the leading class itself exceeds twice the width, its first 2 x width members (tie-convention order) are admitted and the tied members left out are recorded as `death_screen_tie_class_at_budget` or `gauge_screen_tie_class_at_budget` (kind `tie_class_at_budget`), a search limit. Fit admitted starts before considering data births, which bypass this screen.

The cut search pins vertex zero on side False and visits the other vertices by descending weighted degree, with index ties following convention d9. Run up to `GAUGE_CUT_LOCAL_SWEEPS` improving single-vertex sweeps from each of the highest-degree `GAUGE_CUT_SINGLETON_STARTS` unpinned singletons, an alternating start and `GAUGE_CUT_GW_PLANES` Goemans-Williamson starts; retain the distinct endpoints at the best integer (cross, within) weight. Move gains are initialized once and updated exactly after each move. A sweep cap can stop before local optimality. The search gives no global certificate.

For the GW starts, approximate the max-cut semidefinite relaxation by the Burer-Monteiro mixing method at rank min(8, ⌈√(2K)⌉ + 1). Stop after a sweep whose summed squared unit-vector movement is below `GAUGE_CUT_SDP_TOLERANCE`, or after 2,000 sweeps for K ≤ 16 and 256 sweeps for larger K. The tolerance is a step-size criterion, not an objective-error bound. Round with 16 random hyperplanes. The private generator uses `GAUGE_CUT_GW_SEED` and CRC-32 of the int64 weights in founder-content order; solve and round in that order, then map back. Production panels have distinct rows sorted by content and remapped assignments. Together with sample-count edge weights, this makes the ordered retained cuts and truncation records invariant to founder/sample input order for distinct founder rows. Equal rows keep input order and are excluded by the distinct-row production contract. Convention d9 reverses both local-search index ties and cut ordering; keeping d9 restores normal behaviour.

The SDP only supplies extra valid cuts. Integer local search scores every endpoint exactly; finite or unconverged mixing affects proposal coverage, not the validity of a cut score. Keeping the singleton and alternating starts ensures that adding GW starts cannot lower the best weight found. The tied family and retained prefix may change, so released discovery panels may change. No production SDP certificate or approximation ratio is promised.

Implementation: [science/discovery/moves.py](../../haplotype_reconstruction/science/discovery/moves.py).

Parameters by name: `gauge_screen_width`, `death_screen_width`, `max_cut_ties`, `max_proposals_per_expansion`, `MAX_CUT_CACHE_ENTRIES`, `GAUGE_CUT_GW_PLANES`, `GAUGE_CUT_GW_SEED`, `GAUGE_CUT_SDP_SWEEPS`, `GAUGE_CUT_SDP_TOLERANCE`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

With fixed limits on starts, rank and sweeps, local search and mixing each take O(K²) work per parent.

<a id="di16"></a>
## di16 Data births

Construct observed-cell dosage and population seed rows, rank complete seed classes, and apply the founder-count-dependent target, budget and hard cap. The dosage families are the two coherent hardenings of the tied cells, lowest and highest dosage, in the block's presentation ([di01](#di01)): the lowest dosage of an unobserved cell is the cohort-major homozygote of its site, so a subtraction seed fills what a sample does not show with the major allele (or, in the other family, the minor allele) whatever the input calls REF. Population rows use the observed cells' normalised ALT fractions. Fit admitted new-row starts. Keep complete endpoints with the requested larger count; collapsed endpoints on this route do not recurse into smaller counts.

Implementation: [science/discovery/moves.py](../../haplotype_reconstruction/science/discovery/moves.py).

Parameters by name: `data_birth_attempts_factor`, `data_birth_children_factor`, `data_birth_tie_budget_factor`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

The attempt and distinct-child ceilings grow as O(log K). With I iterations, the fixed-count fitting work is O(I N L K² log K) per expansion.

<a id="di17"></a>
## di17 Soft-residual records and dominant-partner routes

Create soft-residual records in sample/row order and retain complete dominant-partner route classes using the probability band. Route membership is set-valued; no convention selects one member of an equal band. Missing cells do not supply residual support.

Implementation: [science/discovery/residual_births.py](../../haplotype_reconstruction/science/discovery/residual_births.py).

Parameters by name: `min_soft_responsibility`, `residual_call_probability`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N P L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di18"></a>
## di18 Residual grouping (density groups, edge clique cover, per-component size-class budget, lifting)

Group residuals with density geometry and an edge-clique cover, then apply the alternative-size-class budget separately to each connected component. Above `landmark_budget` the Hamming diameter limit applies to the anchors. Lift retained groups to the original records by nearest-anchor membership, including ties. Distances between lifted members may exceed `max_cluster_hamming`. The cover represents bounded pairs, not every larger clique; crowding one component cannot consume another’s allowance.

Within a component the budget counts distinct clique groups by size class, largest class first. A class is admitted whole while the running count stays within `max_alternative_groups`. The class that crosses the budget is admitted whole when the count then stays within twice the budget, and is omitted whole otherwise; every smaller class is omitted. No class is ever admitted in part. A largest class that alone exceeds twice the budget therefore leaves the component without any clique group, and the omission is recorded as `residual_group_tie_class_at_budget`: 200 groups of one size against a budget of 64 admit none. This differs from the general rule of [di02](#di02), which keeps the first members of an overlarge leading class.

Implementation: [science/discovery/residual_births.py](../../haplotype_reconstruction/science/discovery/residual_births.py), [science/discovery/_cliques.py](../../haplotype_reconstruction/science/discovery/_cliques.py).

Parameters by name: `max_cluster_hamming`, `min_residual_joint_known_fraction`, `max_alternative_groups`, `landmark_budget`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(R^2 ceil(L/64)); O(E A ceil(A/64)); O(A^3 ceil(A/64)). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di19"></a>
## di19 Soft candidate consensus, emission order and soft births

Form each soft candidate’s consensus from its supporting residual records and order candidates by the declared support classes. Harden and deduplicate novel rows (a consensus within the `probability` quantum of 1/2 takes the population row of the cells' normalised ALT fractions, in the block's presentation, [di01](#di01)), then screen the resulting soft-birth starts by their assignment-only NLL within K under `soft_birth_screen_width`. Only leading whole NLL classes are fully refitted; straddling classes fit through twice the width, and larger classes after admitted classes are omitted whole. Record all screen exclusions as `soft_birth_screen_ranked_truncation`, except the tied members left out of an overlarge leading class, which admits its first twice-width members and records the rest as `soft_birth_screen_tie_class_at_budget` ([DI25](#di25)). The emitted-row count precedes screening; the omitted-start count includes the screen. Integer support classes and probability bands preserve complete alternatives during generation. Data births are not screened.

Implementation: [science/discovery/residual_births.py](../../haplotype_reconstruction/science/discovery/residual_births.py), [science/discovery/moves.py](../../haplotype_reconstruction/science/discovery/moves.py).

Parameters by name: `soft_birth_screen_width`, `candidate_call_probability`, `min_candidate_known_fraction`, `min_dedup_joint_known_fraction`, `min_dedup_bidirectional_coverage`, `dedup_hamming_fraction`, `min_unique_sample_support`, `min_effective_sample_support`, `max_proposals_per_expansion`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(members x L); O(C (K + C) L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di20"></a>
## di20 Birth-delete replacements

Exclude every member of the frozen parent class before applying the birth-delete replacement budget to ranked birth classes. Rank the admitted starts by assignment-only NLL within each K, keep leading whole classes under `replacement_screen_width` with a twice-width straddling allowance, and refit in their original order. Record screen exclusions as `replacement_screen_ranked_truncation` (the tied members left out of an overlarge leading class, which admits its first twice-width members: `replacement_screen_tie_class_at_budget`, [DI25](#di25)), in addition to generation omissions. This is a screened neighbourhood, not exhaustive fixed-count search.

Implementation: [science/discovery/moves.py](../../haplotype_reconstruction/science/discovery/moves.py).

Parameters by name: `max_replacement_children`, `replacement_screen_width`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: The replacement budget bounds fitted starts per call; the offered neighbourhood grows with births times K.

<a id="di21"></a>
## di21 Search archive per K

Maintain a permanent fitted-key archive and bounded per-count beams of whole NLL classes. A key removed from the beam is not fitted again merely because it is encountered again. If a leading class exceeds the beam allowance, that count’s beam can be empty while its last scored class remains eligible for selection.

Implementation: [science/discovery/search.py](../../haplotype_reconstruction/science/discovery/search.py).

Parameters by name: `beam_width`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n K L); O(n log n). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di22"></a>
## di22 Score refresh and exact-score backstop

Refresh panel scores in the declared count-distance order and count exact-score cache misses against the backstop. Evicting an exact numerical score leaves its key digest in the charged set, so recomputation cannot spend the scientific budget twice. Preserve the selection classes scored before the backstop stopped refresh.

Implementation: [science/discovery/search.py](../../haplotype_reconstruction/science/discovery/search.py).

Parameters by name: `exact_score_backstop_base`, `exact_score_backstop_per_founder`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K); O(N L K^2); O(N L K^3). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di23"></a>
## di23 Selection, winning set and score margin

Form chained score classes across represented founder counts, select the preferred count, and carry the winning panels of that count. A panel from another count can bridge a score class but is never emitted as a winning alternative. Record score margin and ambiguity before known-content deduplication.

When a selected panel has at least two founders, a symmetric dropout-null screen checks every row with at least one active known-partner carrier against each of its nearest other rows in Hamming distance. Only known-partner carriers enter the statistic (unknown-partner states lack a fixed partner allele to separate homozygous-over-heterozygous from heterozygous-over-homozygous cells without introducing cohort-frequency bias); over per-bin RLE segments (`BinAssignments`), known-partner segments are guarded strictly by `seg_b < k` (never `seg_cat == 0`, so tied category-0 meets whose meet pair is `(r, K)` never index out of bounds). Across those carrier cells observed at differing sites, opposite-homozygous and heterozygous-over-homozygous cells contribute their log-likelihood difference ``ll_r - ll_x``, while homozygous-over-heterozygous cells contribute ``min(0, ll_r - ll_x)`` (the cell-wise profile log-likelihood ratio against symmetric allele loss on heterozygous genotypes). This statistic is strictly invariant under REF/ALT allele exchange. A row with non-positive score against a nearest partner whose reverse score is strictly positive is an asymmetric dropout shadow and proposes deleting that row; a mutual non-positive pair (or a partner without known-partner carriers) proposes deleting either row. Candidate reduced starts are refitted at fixed founder count with both usage schedules, scored by the panel score (outside the search's `exact_score_backstop` budget) and selected by the same score tie-class rule, repeating greedily while a shadow remains.

This single-block screen operates purely on depth-conditioned genotype likelihoods and therefore has an identifiability boundary: when an intact private-allele founder differs from a nearest partner at sites where every carrier's other copy agrees with the differing alleles, its depth-conditioned single-block genotype likelihoods are indistinguishable from a non-depth-depleted dropout shadow of that partner. Whenever the screen reduces the winning set, the search status records `shadow_merged` (`True`) and the signed marginal log-score change `shadow_merge_delta_nats` (post-merge minus pre-merge log-score in nats), and keeps `certified` (`False`) so the reduction remains explicit (its `score_margin` can be negative when the pre-merge count retains a higher marginal log-score). Measured on simulations: where no allelic dropout is simulated the merged panel scores below the pre-merge winner in about 98 % of merges, and a rebuild of seven chromosomes with the screen bypassed has 1.3 % fewer final-panel allele errors, three more label switches and the same founders; on simulated dropout the screen removes 95 of 102 dropout shadows and none of 114 intact near-duplicate founders. Intact founders that appear with contrasting partners or distinct phase in neighbouring blocks are resolved during cross-block local selection and assembly.

Implementation: [contracts/discovery.py](../../haplotype_reconstruction/contracts/discovery.py), [science/discovery/search.py](../../haplotype_reconstruction/science/discovery/search.py), [science/discovery/shadows.py](../../haplotype_reconstruction/science/discovery/shadows.py).

Parameters by name: `WIDE_CLASS_QUANTA`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n log n) for score-class selection; up to K - 1 greedy dropout-null merge steps, each taking O(K^2 L + N K L) to screen and refitting up to K candidate (K - 1) deletion starts when shadows trigger (outside `exact_score_backstop`). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di24"></a>
## di24 Expansion loop (phases, improvement, replacements, bridge, expansion backstop, stop)

Expand every parent in a selected class before testing improvement. Deaths, gauge rewires, soft births and replacements use their separate fixed-row NLL screens before complete refits; data births, including bridge data births, retain their full existing route. A small family already within its screen width needs no preliminary score. Assignment-only scores reuse the ordinary fit caches when the ordered panel agrees with the subsequent refit. Refresh panel scores and compare with the pre-expansion value. Bridge and backstop rules retain whole straddling classes within their hard allowance; accumulate every omission and heuristic-cut flag. Fixed-row ranking is a predictive search assumption, not an admissible convergence bound.

Implementation: [science/discovery/search.py](../../haplotype_reconstruction/science/discovery/search.py).

Parameters by name: `expansion_backstop_base`, `expansion_backstop_per_founder`, `beam_width`, `death_screen_width`, `gauge_screen_width`, `soft_birth_screen_width`, `replacement_screen_width`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

For highest searched count R, O(R) parent expansions each have fixed-width ordinary screens and O(log R) data-birth starts. With I fit iterations, these fits take O(I N L R³ log R) in total. Each simultaneous deletion screen is quadratic in the current count. Fixed-K frontiers group unordered row pairs by the smaller id and label the larger id directly within each bucket. This takes O(P K²) time and storage for P batched panels, additive over memory splits.

<a id="di25"></a>
## di25 Search status: limits, omissions, search_incomplete, unresolved, certification

Derive incomplete, unresolved, omission and certification fields after search. These diagnostics do not steer another search step. An unresolved block has no usable panel; a bounded but resolved result remains explicitly distinguishable from a certified search. The four `*_screen_ranked_truncation` causes describe starts deliberately excluded by fixed-row ranking. They do not set `search_incomplete` or computational-limit flags. A screen whose leading class alone exceeds twice its width admits that class's first twice-width members (tie-convention order) and records the tied members left out as `*_screen_tie_class_at_budget`, which does set them. Certification, when otherwise available, covers the generated and screened neighbourhood, not the excluded starts or all possible refitted neighbours. Computational omissions elsewhere, including gauge-cut truncations, still prevent certification.

Implementation: [science/discovery/search.py](../../haplotype_reconstruction/science/discovery/search.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Linear in accumulated search diagnostics; omission lists can grow throughout archive expansion.

<a id="di26"></a>
## di26 Raw allele release rule

Evaluate raw allele evidence and informative carrier support in either direction across per-bin RLE assignments (`BinAssignments` when present, else whole-block assignments), then apply the named pseudo-probability and minimum-support gates. Each sample counts at most once per founder/site when its absolute contribution (uncapped) exceeds the cell band, whether it favours REF or ALT (applying the cell tie band before uniform tie weighting); its signed contribution still enters the pseudo-odds. Selection’s favourable-carrier statistic is a separate rule. The zero-contribution boundary uses its declared tie band; the release probability gate remains its continuous comparison. Withheld alleles remain unknown rather than adopting the latent fit.

Implementation: [science/discovery/api.py](../../haplotype_reconstruction/science/discovery/api.py), [science/discovery/release.py](../../haplotype_reconstruction/science/discovery/release.py).

Parameters by name: `min_call_probability`, `min_supporters`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(K L x memberships per founder); O(N L); O(N K L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="di27"></a>
## di27 Block product: latent, latent_unknown, tied alternatives, shared calls, unknown_mass

Keep the latent representative separately from released calls and unknown-copy mass. The block also stores its counts: the unknown copies of the winning panel first in the forward canonical content order, independent of the displayed tie representative (weighting each sample's MAP unknown-copy counts by its observed-site fraction across RLE segments) among the 2 copies of every sample with an observed discovery site (0 and 0 for a block without a selected panel), beside the panel in its published record, so that the contig's estimate of the unexplained copy's mass ([ux01](observation.md#ux01)) is read without decoding the panels. Form shared calls across the winning same-count alternatives, retaining known-content alternatives only where distinct. A tied fit can therefore have no distinct released alternative while its search ambiguity flag remains true.

Implementation: [science/discovery/release.py](../../haplotype_reconstruction/science/discovery/release.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: One allele release per retained alternative plus intersection/deduplication over K L cells.

<a id="di28"></a>
## di28 Records, resume and stage execution

Partition the contig on the working genetic map into `DiscoveryPlan` (`schema = 2`, carrying `blocks` and `block_spans: int64[B, 2]`), declare independent block tasks from checked evidence and parameters, publish each typed product under its derivation (binding the working map digest), and assemble results by block index. Reuse requires checked publications, not arrival order. Worker count and storage route change scheduling only. A block that runs for longer than `execution.progress_minutes` snapshots its search at expansion boundaries (`SearchState.snapshot`: the archive, score cache, soft-birth memo, expansion sets, completeness, offsets, limits, omissions, counters and tie counter), and a stopped run resumes it from the last snapshot with the same released block ([eng-08](execution.md#eng-08)). The evidence-only workspaces and their fit and clustering memos are rebuilt from the inputs instead of saved: the memos are exact, so the resumed block refits what they held with equal results; only the diagnostics' fit-schedule and endpoint-family counts then count those refits.

Implementation: [stages/discovery/tasks.py](../../haplotype_reconstruction/stages/discovery/tasks.py), [science/discovery/run.py](../../haplotype_reconstruction/science/discovery/run.py), [stages/discovery/records.py](../../haplotype_reconstruction/stages/discovery/records.py), [contracts/discovery.py](../../haplotype_reconstruction/contracts/discovery.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Sum of independent block costs; resident transition and pattern workspaces are per active block worker.

<a id="di29"></a>
## di29 Convention-reversal switch and diagnostics

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Pass the resolved reversal and diagnostic settings explicitly into named tie policies. Reverse declared arbitrary conventions while retaining model priors and fixed category preferences. Emit typed counters and optional census data; diagnostic collection must not feed decisions.

Implementation: [science/discovery/__init__.py](../../haplotype_reconstruction/science/discovery/__init__.py), [science/discovery/diagnostics.py](../../haplotype_reconstruction/science/discovery/diagnostics.py), [core/ties.py](../../haplotype_reconstruction/core/ties.py), [science/discovery/search.py](../../haplotype_reconstruction/science/discovery/search.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Constant work for a disabled event; enabled recording grows with emitted counters/events.

<a id="di30"></a>
## di30 Calibration of the search posterior

Local selection's posterior P(ALT) of a founder allele (discovery's and selection's release kernel reads the summed
log-likelihood ratios of the allele's informative carriers as log odds) is overconfident on known truth: carriers
that are not what the search assigned (a chimeric row, a wrong state, a contaminated read set) add ratios that are not
independent evidence, and a site can lie outside the panel's model altogether. The posterior is therefore calibrated
from the panels' own data, without truth, at the first contig-level step after local selection: the input of every
assembly role (the context roles read the initial and first rounds' panels, the final role the last round's). Every
likelihood of assembly reads the calibrated posterior: the prepared panels' allele reading at the release level, their
stored probabilities, and the read-sharing correction's objective sites. Local selection's released calls and its
stored product are unchanged; what the context refit reads changes only through the context assembly's components.

The calibration has two terms, fitted once per contig and round on the round's panels.

- Held-out carriers (the confidence map). Given the panel's MAP rows (cells whose stored posterior is exactly 1/2 remain
  undetermined `-1`), two copies of one unresolved row share the same allele and therefore score
  as an equal mixture of the two homozygotes. Different unresolved rows and unexplained
  copies retain the cohort approximation. Diploid states are
  row pairs, a row paired with one unexplained copy (the cohort law, [ux01](observation.md#ux01)) paying the entry cost
  `PATH_DIVISOR` x log((1 - w) / (K w)) (unclipped, as discovery's fit) for the contig's estimated mass w, or two
  unexplained copies. When the block's genetic-map coordinates (`positions` + working `genetic_map`, or `morgans`,
  supplied per contig by `stages/inputs/calibration.py`) span multiple Option 4B Morgan HMM bins (`_cal_hmm_bins`
  grouping consecutive kept sites sequentially while $\Delta M \le 0.025$ cM, `0.00025` M), `assign_states` and
  `block_terms` run exact $O(B K^2)$ switch-aware 1+2-homologue forward-backward max-marginal Viterbi
  (`_cal_viterbi_12_fb`, `_cal_assign_binned_kernel`) with adjacent-bin midpoint edge penalties
  `PATH_DIVISOR * switch_cost(reset_probability(Delta M_e), K + 1)` (charging $c_1$ for a 1-homologue switch, $2 c_1$
  for a 2-homologue switch, plus `entry` per added unknown copy), so genuine within-block crossovers on wide discovery
  blocks do not corrupt held-out carrier evidence or inflate failed-site LLR. Per sample and bin,
  `_cal_assign_binned_kernel` decodes both a coherent forward Viterbi path `(a_bin, b_bin)` within `sample_tie`
  (`BlockQuanta.floors().sample`, $2^{-13}$ nats) of $V^*$ and a symmetric fewest-unknown-copies tie-band `meet`
  `(car_a, car_b)` (multiset intersection `_cal_meet_pairs` over all states in the fewest-unknown-copies category
  achieving max-marginal $\alpha[\mathrm{st}, b] + \beta[\mathrm{st}, b] \ge \min(\mathrm{bin\_max}, V^* - \mathrm{sample\_tie})$,
  setting unmatched slots to the unexplained copy $k$), which drives the per-bin held-out carrier histogram
  (`_cal_heldout_binned_kernel`) strictly invariantly under row permutations and REF/ALT swaps. When map coordinates are
  omitted or fall inside a single bin, whole-block assignment runs with the matching symmetric fewest-unknown-copies
  tie-band `meet` over states within `sample_tie` of the whole-block maximum. A carrier's ratio
  d = log L(ALT) - log L(REF) holds its partner's allele fixed (an unexplained or undetermined partner draws from the
  cell's cohort frequency; a homozygous state compares the two homozygotes); only carriers with both |d| and rest |E_-n|
  beyond the release kernel's cell tie count. Each informative carrier is held out: with E_-n the rest of the cell's
  evidence and a = d sign(E_-n), the continuous logit u = logit h in
  [0, `science.shared.parameters.CALIBRATION_LOGIT_MAX`] that maximises sum [-logaddexp(0, u) + logaddexp(0, u + a)]
  over the carriers of each bin of |E_-n| (the two-point mixture whose likelihood ratio between a right and a wrong rest
  is e^a) is found by bisection on its cancellation-free derivative. The map is the exact continuous isotonic
  maximum-likelihood fit, non-decreasing in |E_-n|: adjacent bins that violate the order are pooled and re-maximised on
  their summed log-likelihood profiles. Each profile is strictly concave in h, so this is the exact constrained maximum,
  and a bin whose profile is flat (few or uninformative carriers) cannot move its informative neighbours. A cell reads
  its bin from the symmetric tail magnitude |logit P| = log(1 - q) - log(q) with q = min(P, 1 - P), taking that bin's h
  for its MAP allele.
- Failed sites (the site term). At each kept site llr = log P(observed samples | cohort law) - log P(observed
  samples | assigned states), where each sample's panel log-likelihood `panel_ll` at the site's bin (or whole block on
  single-bin calls) is the exact single-site log-likelihood of the unique winning-category state when untied, or the
  uniform tied-state mixture `logmeanexp` over all tied states in that winning category when multiple states fall inside
  the tie band (strictly row-permutation and REF/ALT-swap invariant); the share s of sites outside the panel's model is
  the maximum-likelihood weight of a two-class mixture over sites. Check the constrained endpoints
  before bisecting the derivative, retaining the conventional 0.001 for a flat nonempty fit. Then phi = s e^llr / (s e^llr + 1 - s) is the
  site's failure posterior. At a failed site a founder allele is drawn toward the site's cohort ALT frequency f, clipped
  to preserve allele polarity and never increase confidence above P_map.

With `mixed = (1 - phi) P_map(ALT) + phi f`, `P_calibrated(ALT)` is `clip(mixed, 1/2, P_map)` when `P_map > 1/2`,
`clip(mixed, P_map, 1/2)` when `P_map < 1/2`, and `1/2` when `P_map = 1/2`. Exchanging REF and ALT maps P to 1 - P and
f to 1 - f, leaves undetermined `-1` cells, llr and aligned ratios invariant through swap-symmetric arithmetic, and
preserves allele polarity without inventing calls at failed sites. A row with no determined allele takes no copy.

Identifiability. One bin identifies only the probability q that a held-out carrier's effective allele agrees with
the rest; a carrier error rate r and a cell error rate 1 - h give q = h (1 - r) + (1 - h) r. The map reads all
disagreement as cell error, so where carrier errors are independent of the cell it is conservative: at a planted
carrier error rate r and no cell errors it states P(wrong) = r. Row-identity errors (a row that copies another founder
over a stretch) leave the carriers consistent with the stored allele and are not seen by any carrier statistic.

Known truth (30 simulated designs, the stored posteriors of discovery, the three selection rounds and the two context
refits replayed on a weighted sample of cells): the stored posteriors are overconfident by factors of 2 to 150 at
stated errors below 0.05, and releasing at `science.shared.parameters.RELEASE_ERROR` leaves 0.046 to 0.069 % of
released cells wrong per stage (over the budget on 2 to 8 designs). The calibrated posterior, fitted per contig, leaves
0.013 to 0.027 % wrong and is calibrated in every bin of stated error from 1e-4 to 0.5 pooled over the designs, except
underconfidence by a factor of about 2.5 between 0.02 and 0.2 in the second context refit; it releases 6 to 10 % fewer
cells. Counting every cell of the three selection rounds through the built calibration, the stored posteriors leave
0.059 to 0.063 % wrong (over the budget on 14 or 15 designs per round) and the calibrated ones 0.018 to 0.022 %, over
the budget on f3c in every round (0.113 to 0.118 %) and on f3c2 in the last (0.110 %); pooled, one bin of the last
round, stated errors between 1e-4 and 2e-4, is wrong 2.2 times as often as stated, far below the budget. Where the stored posterior is already calibrated the calibration changes little.
Local selection's stored posterior is exactly 0 or 1 for most cells, so on a design whose confident cells are wrong at
about the budget the map states about the budget for all of them (one design of the 30 then has almost no cell above
the budget's posterior; assembly reads alleles at local selection's release level, not at the budget). A fit per run
instead of per contig lowers the wrong share by at most 0.003 percentage points. Discovery's own posterior is not
calibrated: no output depends on it after local selection.

Implementation: [science/shared/calibration.py](../../haplotype_reconstruction/science/shared/calibration.py),
[stages/inputs/calibration.py](../../haplotype_reconstruction/stages/inputs/calibration.py),
[stages/assembly/tasks.py](../../haplotype_reconstruction/stages/assembly/tasks.py).

Parameters: none independent. The bins of |E_-n| and of the aligned ratio and the upper logit bound
(`science.shared.parameters.CALIBRATION_EVIDENCE_EDGES`, `science.shared.parameters.CALIBRATION_TERM_EDGES`,
`science.shared.parameters.CALIBRATION_LOGIT_MAX`) are computational resolution: grids twice as fine below 40 nats
move a released wrong share by at most 0.003 percentage points, less than the spread between replicate designs. The
fit is recorded in each assembly role's completion summary (`calibration`: the map, s, the carriers and sites fitted).

Cost and scope: O(N K^2 L) pair emissions, O(N B K^2) exact forward-backward max-marginal Viterbi over B Morgan HMM bins, and O(N L) carrier ratios per block (a sample carries at most two rows per bin), in parallel over blocks; one fit per contig and round.

<!-- named mechanism anchors -->

## Named mechanisms

<a id="search-status"></a>

**Search status:** see [DI25](#di25).


Pair-backed evidence-v2 observation masks use the same lazy block intervals as GL declarations. A task gathers its original bool block before the unchanged discovery kernels; declaring all blocks does not recreate a resident whole-contig mask.


### Emission frontier partitioning

Fixed-K starts share emission contractions within a frontier. A frontier is split
recursively when its shared emission tile cannot retain the target sample-vector
width within the numerical worker's scratch allowance. Each part evaluates every
state and sample of its panels; concatenation restores the original start order.
A single panel may use a narrower sample tile. This partition controls scratch
and locality only: it imposes no founder, start, iteration or state budget, and
leaves each state's ascending-bin summation and switching recurrence unchanged.
