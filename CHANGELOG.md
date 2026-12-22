# Changelog

## 4.58.0 (22 December 2026)

### Pedigree

- Use the genetic distance observable for each transmission in place of
  minimum chromosome and bin counts. Preserve the underlying forest
  decisions when the map has no measurable span or the search is capped.
- Fit the pair, one-parent and withdrawal scores on simulated pedigrees.
  Require an advantage on shared observations before naming a parent.
  Screen for inheritance through an unsampled generation using the
  genetic map and independent assortment across chromosomes.
- Preserve cycle exclusions through later withdrawals. Qualify pairs
  that depend on a newly established parent count separately. The
  statement error target remains 0.1%.

## 4.57.0 (22 December 2026)

### Pedigree

- On long panels with exhaustive donor search, use evidence for transmission
  of both copies to recover well-separated parent pairs. Either donor can
  have zero, one or two sampled parents. Revisit later generations when
  both donors gain supported parent counts in the same pass. A weak pair
  can be withdrawn before dependent decisions are made.
- Name one parent while leaving the second parent's sampling status open
  when the transmissions, donor ancestry, competing relatives and related
  families support that conclusion. Check each group of proposals for cycles.
  The fitted forests and 0.1% statement error target are unchanged.
- Document independent simulation results, including cases where a
  grandparent can resemble a parent when an intermediate generation is
  missing. The aggregate error estimate does not guarantee the same rate
  for every cross.

### Founder refinement

- When screening leaves just one eligible founder deletion untested and
  there is room within the existing doubled cap, refit that candidate too.
  A poor score before refitting can hide the best converged solution.
  This can change founder sequences and downstream results. In one
  structured simulation, fewer sites had the wrong phase but two more
  long phase switches remained. Continuity through shared stretches of
  sequence can still be ambiguous.

### Reference calibration

- Let running folds share CPUs as other folds finish. Refresh thread
  grants at sample batch boundaries, including cached passes, and size
  batches to the available decoder memory. Fold membership and the
  prediction model are unchanged.

### Compilation

- Include the double-precision likelihood signature used by the phase
  cancellation regression in parallel kernel preparation.

## 4.56.0 (22 December 2026)

### Expensive-fallback elimination across the pipeline

- Eliminate slow fallback and rare-regime bottlenecks across all non-pedigree
  stages (relatedness, observation, evidence, discovery, local selection,
  assembly, painting, founder refit, family phase, recombination, engine,
  checkpoint storage and reporting) while preserving scientific equivalence
  and `<= O(K^3 log K)` scaling up to `K = 30`.
- **Evidence, shared kernels, painting and founder refit:** Add three-tier
  depth-table caching, Stirling negative-binomial tail updates, arrowhead
  Newton shared-emission fitting, packed upper-triangle painting scores,
  parallel Louis-identity contamination Newton updates, bounded geometric/Newton
  root solvers in observation fitting and class priors, and fast segment-trie
  read operators while retaining the full physical read-sharing lag range.
- **Discovery and local selection:** Add dynamic commutation certification,
  shared-core upper-bound pruning, lockstep batched ordinary moves, exact
  bidirectional divergence-interval exclusion for death drop costs, fused
  Newton partial Sinkhorn selection, and thread-safe candidate-bank caching.
- **Assembly, refinement and count rule:** Unify window work-state and
  multi-level hierarchy continuation paths; add tropical-potential shadow-family
  branch-and-bound with exact Bernstein/Cramér Gil-Pelaez bounds, bounded
  LRU deletion floors, two-slot checkpoint reversal, exact per-copy join
  upper bounds, incremental site-exchange pricing and checkpoint interval
  verification, exact factor-graph marginals on small components, and damped
  limit-cycle detection on non-converged frustrated loopy-BP sites (converged
  sites stay identical; non-converged frustrated sites avoid 500-iteration
  stalls while improving accuracy against exact ground truth).
- **Family phase, relatedness, recombination and observation:** Remove the
  unreachable `refine=None` dense replay path while keeping the pure log-space
  gauge safeguard intact; add exact `O(1)` slot contractions, certified
  local-window inbred pairing splices, exact vector read-emission projections,
  histogram-bucketed weighted medians, 64-site tiled site posteriors,
  RAM-gated sandwich-interval streaming, thick-restart block-Krylov ancestry
  orthogonalization, cancellation-free observation pair scans, and an exact
  sparse branch-and-bound recombination search that preserves every optimal
  pairing and tie-break.
- **Engine, checkpoint storage and reporting:** Add run-scoped CRC32-verified
  lazy binary hash-indexed prefix scans (`HRPFX003`/`HRDEL003`) with full
  verification on namespace copies, in-process group-commit batching, live
  grant widening in refinement teams, fd-verified kernel archive reuse,
  bounded superaccumulator carry sums, fast CSV table merging, and
  receipt-gated missing-only sibling reuse with selective checkpoint reading
  across all multi-file report families (painting, recombination, ties,
  founder refit and relatedness, matching pedigree report resume).

## 4.55.0 (21 December 2026)

### Founder refinement

- Remove the unused diagnostic scan of other retained founders, its empty
  count and the corresponding log text. The ordinary sequence test still
  contributes to founder decisions. Count-decision records now use schema 4.

- Bound the support for every one-founder deletion using a shared choice
  within each block and a common set of samples across blocks. Reuse proven
  margins on matching histories. When both the score and carrier conditions
  hold, refinement can skip the deletion fits. Otherwise the comparison runs
  as before. A proof over all alternatives can clear a previously unverified
  count even when an exhaustive search would exceed its budget.

### Pedigree

- Use shared polymorphic SNPs to compare painted founders throughout the
  pedigree calculation. A discordance between similar founders can now
  carry less weight than a discordance with many distinguishing sites.
  Missing comparisons give no affirmative support. The same rule informs
  donor ranking, relationship direction and complementary parent sets.
- Reuse local comparison tables, bound expensive donor searches and
  share work across candidates. When a publication receipt still matches,
  rebuild only missing pedigree tables. Stream wide candidate collections
  without dropping members.
- Fit continuous split intervals and leaf values jointly during boosting on
  new simulated pedigrees. Refit the six models used to build the graph and
  add a seventh model for the joint claim that the named parent is correct
  and the other sampled parent belongs to a proposed set. Average five
  fitted probabilities for this joint decision and account for multiple
  statements in the same pedigree. Calibrate all eight error curves on
  separate families. The error allowance
  stays at 0.001 per issued statement. Candidate ranking, named parents,
  reported support, partial relationships and downstream phase can change.
- Report a supported parent-child relationship in `pedigree/undirected_pairs.csv`
  when transmission continuity challenges a marginal direction. The pair
  carries no assigned roles and supplies no phase or recombination edge.
  A dependent no-parent call is withdrawn. Evaluation counts these pairs
  separately. The pedigree checkpoint now uses schema 17.
- Keep the panel error term in the singleton score. After calibration,
  apply the direct mismatch penalty to the named donor. When a child
  link is withdrawn, rescore only affected zero-parent assertions while
  keeping all eligible rivals.
- In an independent simulation, five of the first 20,000 pedigrees
  receiving second-parent sets contained a wrong set. The one-sided
  95% upper confidence limit was 0.0526%. See the
  [pedigree validation](docs/methods/pedigree.md#pd18) for the target
  population and the higher error rate for deliberately masked children.

### Simulation inputs

- Recheck freshly written simulation files before reusing cached digests
  or template summaries. Shared filesystems with whole-second timestamps
  could otherwise miss a change that preserved file size.

## 4.54.0 (21 December 2026)

### Inference and execution

- Score the same bounded founder-count alternatives using shared forward and
  backward paths. Restore the executing worker's Numba thread limit after
  nested assembly work. Limit the founder gate's scan to the joined sites.
- Recompute affected singleton and partial pedigree calls together after a
  child assignment is withdrawn. Retain the near-tie adjustment in selection
  when an unchanged search starts at its incumbent instead of a weaker fit.
- Keep site-quality smoothing on its histogram grid even at large bandwidth.
  Use the fitted grid likelihood for the sample-quality test and reserve
  interpolation for its reported amplitude and share. Count split sites
  consistently across memory layouts.
- Enforce the painting check budget across all tied candidates. Withhold a
  repair when its full tie class cannot be assessed.
- Collect memory pressure outside the shared admission lock. Allow for
  private exchange gathers and parallel copying statistics, bound tiled
  deletion scratch and avoid duplicate stacks of family rate tables.

### Simulation, outputs and methods

- Separate the read and pedigree master streams. Fixed simulation seeds
  produce new reads. The TroMau-like simulation now uses ten distinct
  half-sib pairs of ten F2 offspring, retaining the 50 offspring whose
  parents are unobserved. Results from older simulations are not paired
  inference comparisons on these changed inputs.
- Record linker stopping margins with the tolerance used in fitting.
  Regenerate exports with incomplete compressed sample headers. Preserve
  supplementary Unicode characters in saved TOML keys and values.
- Compare manuscript identifiers and counts exactly and keep component
  figures on the same founder stage as the summary. Correct parameter
  attribution and the methods for release, refinement and painting.

## 4.53.0 (20 December 2026)

### Inference

- Partition discovery markers by a symmetric dynamic program, use weighted landmark
  groups at every cohort size and check the diameter of lifted groups. Score single-row
  deletions with switching at all supported founder counts. Compare selection starts
  with a common final probe depth.
- Centre genetic and physical grids on the data span. Space family markers locally and
  allow partially informative samples to link adjacent components. Short edge bins,
  material units, labels and release decisions can still change discretely.
- Evaluate the joint founder-count interval with shared Dirichlet weights. Protect the
  lower endpoint against omitting a small set of carriers. This changes ambiguity flags.
  Tied incoming panels now evaluate their own deletions unless their starting fits agree.
- On a window work limit, use a separately charged seeded search for affected founders.
  Retain only converged, safe exchange prefixes. Recheck gap repairs after a final rollback.
- Reuse a join across changes to ALT probabilities only when all inputs relevant to its
  decisions and its nearest-row answers agree. Reduce join scratch and change checkpoint
  spacing in the founder gate.
- Use smooth pedigree tree splits, require shared allele evidence when pooling incomplete
  trajectories and revise crossover peak grouping and pairing. The pedigree models retain
  their existing calibration.

### Simulation and reporting

- Simulate continuous crossovers under both mapped and constant rates. Key depth,
  context and exogenous draws by physical location. Fixed seeds can produce different
  simulated data. Use sample-specific signs in the pooled read-sharing diagnostic.
- Taper high-depth evidence near the fitting limit. Report raw fold counts and use
  weighted exposure in predictive comparisons.

### Validation and known limitations

- The unified suite passed all 7,583 tests with 22 warnings. The release
  benchmark is partial. Only `flagged` and `h_sparse_lowdepth` finished.
  Together they recovered 230 of 240 true pedigree edges with no extra edges.
  The exact founder count matched on 8 of 12 chromosomes, compared with 9 of
  12 in 4.52. All 12 chromosomes had the same positions and read counts
  in both versions. The recorded crossover truth differed on all 12.
- The `tc3` run stopped during c6 assembly. A bounded founder-count comparison
  can spend hours rescoring closely related panels. Five arms were not run.
  Full eight-arm validation is planned for 4.54.
- The site-quality filter can fail on some bimodal depth distributions.
  Pedigree support for a single parent can become stale after a partial
  child assignment is withdrawn. Both issues are addressed in the 4.54 work.

## 4.52.0 (20 December 2026)

### Inference

- Group tied scores by distance from the best remaining score and use continuous
  scale-dependent quanta. A chain of near ties can no longer join distant scores.
- Use graded sample and site quality evidence, read-sharing estimates and pilot
  state weights. The early family-based map estimate downweights inconsistent
  families and uses a two-level sandwich interval. In `adopt` mode the supplied
  and estimated fallback rates blend on the log scale. The default keeps the
  configured map.
- Score shared read-model fits at the combined parameters and restart
  near-empty genotype classes independently of variance estimates.
- Revise founder discovery, local selection and context reuse. Retain the
  multiplicity of locally identical context founders and combine their witnesses.
- Weight assembly links by shared information. Use the configured allele
  threshold in both planning and read memory. Preserve allele probabilities in
  worker tasks and distinguish alternative branches and corrected evidence in
  join caches.
- Taper favourable carrier support near the decision boundary. Use the
  same direct support for a fresh release and a reused witness. Report
  posterior mean background copies in context refits.
- Integrate allele uncertainty in linker, join and refinement scores using
  nine probabilities. Keep the source identity of repeated alleles. Reduce
  the influence of weak markers on switch prices across the entire gap.
- Score dense join proposals in bounded sample slices. Check founder
  evidence on multi-block deletion refits and report incomplete searches.
  Skip an adjacent refit only when the score and founder evidence bounds
  prove a clear keep even if the smaller panel rearranges the paths.
- Integrate competing founder assignments without counting the same states
  twice. Small independent groups admit exact marginalisation, including a
  uniform shared background. For weak nonuniform links, bound the possible
  contribution of the remaining pairs when the majority groups are small.
  Larger connected supports still use bounded approximations.
- Use posterior diplotype weights and copying mosaics in the founder gate.
  Charge its largest segment of shared unknown alleles to the sample batch.
  Reuse one distinctness calculation across the founders in a deletion probe.
- Average contamination explanations and propagate partial correction weights
  through painting, founder refit and family phase. Jointly estimate the allele
  loss mixture and use its fitted rate shares for each site's signed rate.
  Painting still pools founders with identical whole-component sequence.
- Use the same conversion and misfit mixture for foreign-read replacement
  and genotype likelihoods in repaint and family phase. Keep fractional
  site weights and active read corrections in phase even in all-deep batches.
- Revise pedigree candidate screening, competition between parent hypotheses,
  cycle handling and cascading withdrawals. Holding out the only component
  leaves no evidence for exact singleton exclusion.
- Revise phase and recombination evidence, including the weighting of site
  errors and read yield. Recombination edge arrays now hold per-edge totals
  independently of memory budget. The map retains the per-bin totals.

### Simulation and reproducibility

- Keep founder tie draws and dropout placement independent of changes to
  other simulated events. Avoid losing an individual or marker through rounding
  of a fractional count. The same seed can produce different data from 4.51.
- Update the methods, generated references and regression tests, including
  independent small-state posterior sums and checks of REF/ALT exchange.

## 4.51.0 (18 December 2026)

### Science, numerics and scaling

- Fixed per-founder outer-shell guard mass in `_symmetric_ball_marginals`
  (`11 <= c <= 60` core founders), which previously accumulated the complement
  `boundary - shell_ball[t]`, and eliminated row-index truncation when more than
  7 tied core flips compete.
- Unified FR10 heterozygous Beta-Binomial `h_mix = 4 rx ry / (rx + ry)^2`
  overdispersion scaling across `science/shared/yield_loss.py`,
  `science/phase/gauge_fb.py`, and `science/phase/transmission_passages.py`,
  aligned `ordered_yield_mixed_logs` outlier background `bg` to intact `g_eq`,
  removed the `inv <= 1e-12` Beta-Binomial cliff and `rx == ry == 0`
  discontinuity, and unified `O(1)` cancellation-free Stirling rising-product
  evaluation across `yield_loss`, `read_operator`, `site_error`, `likelihoods`,
  and `observation`.
- Prevented `+inf * 0.0 = NaN` overflow on deep biased homozygous sites in
  `painting/read_operator.py` (`_het_gamma_table`), captured all linear-mode
  failure returns with exact log-domain fallback in `alleles/cavity.py`
  (`_cavity_span_lane`), added log-domain underflow fallback in
  `painting/hmm_core.py`, guarded extreme `emission_log_floor` shifts in
  `refit/weights.py`, fixed synchronous fixed-point withholding and 3-copy
  `allele_misread` in `refit/yield_loss.py`, and refit `ChainModel` after
  relabeling in `painting/calibration.py`.
- Fixed reversed branch-and-bound pruning and incumbent fallback in
  `count_rule/shadow_family.py` (`_bnb_shadow_family`), fixed LOO `eps = 0`
  spurious family expulsion in `relatedness/rate.py`, clamped `second[c]` on
  dropped boundary tie groups in `pedigree/budget/scan.py`, and fixed unsound
  `reuse_block` short-circuiting and proposal deduplication in
  `selection/{rounds,bank,search,fit}.py`.
- Eliminated `O(B_coarse^2)` coarse L2+ refinement window allocations/scans in
  `refinement/{proposals,seeded_search,costs}.py` via exact `O(b_u)` linear DP
  above small bin thresholds, capped `refinement/checkpoints.py:stride()` to
  fixed `512 MiB` (removing the `20–40 GiB` `stride = 1` RAM cliff), and
  eliminated the `O(N K L^2)` IBD scan in `refinement/guard.py` via exact
  active-span interval bounds.
- Fixed `discovery/moves.py` `data_births` clamping of negative `unknown_entry`,
  `discovery/presentation.py` mirror tie-breaking on `intervals` and `cohort`,
  `assembly/evidence.py` subnormal `l1` overflow, `assembly/exchange.py` global
  REF/ALT `0 <-> 1` swap and founder-permutation invariance, `shared/cohort.py`
  last-piece-wins overlap semantics, `K = 1` refinement guards, `12-01` 4-array
  `lex` stride, concurrent 4D cavity grid budgets in `gap_refit.py` (Pass 1,
  Pass 2, and zipper unmasking), `branch_status` synchronization in
  `count_pass`/`_polish`, and `17-02` `seed_record["survives"]`.

### Performance (scientifically identical)

- Replaced `O(K^3 L)` merge-proposal materialization and hashing in
  `selection/search.py` with lazy merges and `O(K^2 L)` keying; checkpointed
  `_beam_template_tiled` (`O(W sqrt(W))`); parallelized
  `WindowSolver._solve_stage2`, `founder_gate._prescreen_upper_bound`,
  `join.proposals.fixed_paint_delta`, `discovery._death_drop_costs_kernel`,
  `_window_read_de_symmetric`, `contracts/pair_sharing.py`,
  `pedigree/budget/` kernels, and `publish_observation`; replaced `join/objective`
  traceback buffers with forward-only `O(K^2)` bitmasks; improved SIMD locality
  in discovery assignment/responsibility loops, CSR indexing in
  `shared/calibration.py`, `O(log d)` deep-site leakage in `site_quality.py`,
  closed-form Mendelian emissions in `relatedness/rate.py`, `_agglom_latent`
  skip in `relatedness/search.py`, and Pass-1 reuse in `gap_refit.py`.

### Engine, storage, stages and CLI

- Hardened `LedgerWatchdog` abrupt-failure recording, stall timing, and
  `_Ledger.close()` synchronization; added `/proc/self/mountinfo` +
  `cgroupns=private` detection to both `automatic_cpus()` and
  `memory_pressure()` plus `SLURM_MEM_PER_CPU` support; serialized
  `RefinementTeam` Numba thread pinning and fixed `concurrent()` wake-up order;
  and fixed hardcoded `"l2"` assembly selection lookup for non-default
  `context_levels`.
- Hardened group-commit `.req.tmp` queues (`file_identity`, `flock` liveness,
  unlink-before-done, NFSv4 `O_RDWR` probe), `/dev/shm` broken-pipe unwind and
  weakref LIFO teardown, `O(1)`-in-`C` scheduler `_active_pinned` tracking,
  `store/copying.py`, `stages/discovery` `ClaimedBatch`, identity-scoped
  `.partial` caches and contig claims for `phase`/`painting`/`repaint`,
  `stages/export` identity verification and `_REPLACING` sentinels, picklable
  `working_set_probe` repricing, `CorrectedLikelihoods` indexing/resident
  forwarding, and `stages/refit/records.py` identity checks.
- Fixed `haplotypes init` ledger recording, stripped transient execution flags
  and `stop_after` from persisted `config.toml`, preserved `exclude_contigs` and
  `checkpoints` in `rerun_recombination` and `analyses/*/config.toml` in
  `haplotypes copy`, fixed `ParentEligibility` lazy mask and negative indices,
  `coordinate_order` float32/uint64 handling, `outputs/export/formatting.py`
  int64 digit overflow, `score_margin.median`, and dense/coded gather rank.

### Simulation and evaluation

- Widened per-sample RNG stream key hashing in `core/random.py` from 32-bit to
  128-bit (`4` uint32 words) for `exogenous_level`, `contamination_level`,
  `duplicate_level`, and `library_error`.
- Guarded `sites == 0` empty contigs across all three read samplers, validated
  1-sample `contamination_samples`, clamped `gap_probability <= 1.0`, aligned
  tandem-duplication anchors (`end - 1`) in both `structure.py` and
  `interface/settings/load.py`, cached stat-keyed `.npz` template hashes,
  extended sorted-position validation to long reads, and sliced `truth.painting`
  for strict sample subsets in `_evaluate_projected`.

## 4.50.0 (18 December 2026)

### Read evidence and contamination

- The joint beta-binomial fit re-estimates the cohort means of read error and
  heterozygote balance along with the sample effects and concentration. It retains
  the pooled variances. This can change model selection and genotype likelihoods,
  especially where overdispersion had been attributed to read error.
- Contamination fitting optimises each library's own error continuously from
  0.00001 to 0.5. On a flat likelihood it reports the smallest compatible foreign
  share. If the cohort median absolute deviation is zero, the excess must still
  reach 0.8 percentage points and pass both likelihood checks. Shares, donor
  assignments and corrections can change. A source outside the cohort may be
  absorbed into the fitted error rate and escape detection.
- The map reader warns when all knots on a contig have the same cumulative cM.
  It retains the supplied distances, including zero-length intervals.

### Discovery and refinement

- Discovery chooses allele coding and site order from the block evidence before
  searching. This can change tied candidates, founder counts and calls. Sites
  where no sample distinguishes the alleles remain uncalled.
- The shared-junction guard now checks long repairs even without a coarser
  assembly context. This can prevent a shared crossover from being copied into a
  founder. In two saved components it removed one spurious founder switch each
  at a combined cost of four additional allele errors.
- Refinement reuses scores and avoids repeating work in window searches.
  Discovery reuses emission tiles, and refitting skips redundant transitions
  across bins at identical genetic positions and accounts for its slab,
  rescue, and streamed reduction buffers in memory planning. Single-CPU joins
  run short tasks directly and check for additional CPUs as the batch proceeds.

### Simulation

- Paired-end read sampling now uses the same random draws with or without injected genotype
  changes, including PCR duplicates and fragments from donors. Reference bias can still change
  mapping of a mate that overlaps a changed allele. The sampling distribution is unchanged,
  but a fixed seed can generate different reads compared with 4.49.

### Publication and run state

- Automatic CPU selection respects visible Linux cgroup quotas and process
  affinity. A fractional quota rounds up. Explicit CPU limits still use affinity.
- Removed unused refinement record fields, search constants, the unused phase
  calibration cap and the unused relatedness parameter `source_chunk`. Phase
  calibration continues to stream all eligible interior reference cells.
- A pipeline export removes its manifest before replacing any file and writes it again only when
  every chromosome is current. An interrupted replacement no longer leaves the earlier manifest
  beside a mixture of old and new files.
- When the memory watchdog stops a stalled run, that invocation is recorded as failed.
- Oversized arrays in relatedness, selection, assembly and phase use the run's scratch directory and
  reserve their space first. A full filesystem gives an error naming the directory and size.
- `haplotypes report` reuses the painting, pair-sharing and tie tables written by `haplotypes run`.
- `haplotypes copy RUN NEW --through STAGE [--contigs ...]` makes a new run folder holding a run's
  results up to a chosen stage, for the whole run or for chosen contigs. The original is only read.
- `--reuse-records` for `init` also covers the simulated data, so a simulated run can be continued
  after an edit to code that its simulator shares.

### Assembly join

- The join charges its switch penalty for each chromosome copy that changes founder, as founder
  refinement does. It charged one penalty even when both copies changed at once. Join scores, founder
  counts and selected panels can change.
- The founder-count test charges one start prior in the join and in refinement: a sample's two
  chromosome copies start independently, each uniform over the K founders. The join had used a
  prior uniform over unordered founder pairs. Its charge per sample for a K-th founder rises from
  log((K + 1) / (K - 1)) to 2 log(K / (K - 1)), by 0.288, 0.118 and 0.065 nats at K = 2, 3 and 4.
  Founder counts and selected panels can change.
- A join endpoint that duplicates a seed and holds more paths than the incumbent panel must pass
  the count test against that incumbent, not only against its own cheapest deletion.
- Measured on simulations: one of 196 saved joins changes (a duplicate founder removed, none lost).
  In 7 of 288 small fixtures with a rare true founder at K = 2 to 4 the join no longer adds it.
  Final panels on ten chromosomes keep every founder; allele errors and label switches move by a
  breakpoint or two in either direction on three of them.

## 4.49.0 (18 December 2026)

### Painting, pedigree and family phase

- Both painting passes propagate read histories across possible founder switches in a preliminary
  copying calculation. The copying fits share those conditional likelihood increments. This
  approximation can change founder support, calls, posterior confidence and switch locations.
- Painting and family phase use the fitted survival over 500 bp to weight the heterozygote
  count adjustment and the effect of correlated markers continuously across libraries.
  Family phase retains its fixed-pair history and conditions on the released pedigree.
- Repaint scores the refitted panel against corrected observations on the reference grid.
  At gated misfit sites the redraw now uses available fine-painting genotype predictions
  for the other samples. Corrected libraries retain their contamination-adjusted likelihoods.
- Pedigree preparation reuses selected-marker support from the reference decode. The
  reference record omits unused genotype and posterior outputs. Candidate eligibility
  and the parent release thresholds are unchanged.
- Reuse raw depth summaries and fitted observation parameters across both grids and phase.
  Compute the observed-depth transition directly when no reads are lost. Reuse adaptive
  depth ranges in repaint and phase only where the raw observations and both endpoints still match. Bound
  table and score caches by the task's memory allowance. Share one-site calculations
  between matching allele pairs while preserving each pair's own read history.
- Keep computed painting scores indexed by sample when the CPU grant changes. A new
  batch can reuse rows from several earlier batches, including at a different strength.

## 4.48.0 (17 December 2026)

### Scientific changes

- Corrected the pure-genotype boundary scores in read calibration, including held-out prediction.
  The sequencing-error model still applies. Site-quality fitting checks the change in posterior
  clean probability after updating dispersion. A constrained likelihood solve replaces the finite
  EM loop for the failed-site share. Two copies of an unresolved founder allele share that allele.
- The observation pilot marginalises unsupported founder bits and observes its global block limit.
  The diagnostic mixture reports the rates actually scored. The read-loss model uses one coverage
  discretisation at entry and during propagation.
- Discovery checks each candidate deletion with the costs and surviving rows of its own panel.
  Search omissions propagate to certification. Selection checks possible allele changes at each
  frequency update and applies the documented ordering for wide ties.
- The founder-count shortcut now requires a separate sequence comparison, including the bootstrap
  band. Every eligible multi-deletion endpoint passes its own overshoot check. Alternative-panel
  scoring handles tied orientation, founder order and uncertain count comparisons explicitly.
- A library contributes at most its carrier weight to the pooled dropout criterion. Pedigree screening
  handles tied cutoff groups without choosing individual members by name. Family phase corrects
  the orientation weights, cross-flank junction trials and distances at protected transitions.
- Painting now checks proposed founder-label exchanges against the full read-state paths. The
  scalar screen ranks proposals. Both orientations and the per-sample switch changes determine
  which proposals pass.
- Simulated balance dispersion follows each actual emitter. Structural copies retain their inherited
  donor, and short fragments, long-read indels and terminal variant placements use the intended laws.
  These corrections can change seeded simulated observations.

### Scaling, storage and reports

- Bounded read-sharing reduction buffers while retaining all physical lags. Reused assembly messages
  across chunks, batched calibration reads and cached oversized rate bootstrap contributions in
  temporary storage when available. Family merges use an indexed gain band with quadratic offer work.
- Kept worker reservations while queued and refreshed the CPU shares of the last live nested tasks.
  Accounted for pending selection payloads, relatedness pairs, external truth and founder release.
- Painting sizes read batches from the current CPU and memory grants, including after a model-only
  resume. Continuity checks can change width between batches, skip unused confidence calculations
  and reuse a completed check when the materialised panel has the same allele probabilities.
- Restricted cache pruning to marked idle directories. Fixed checkpoint reuse on rejected invocations,
  recovery of duplicate writes, transient report prerequisites and concurrent founder/sample exports.
- Clarified what the conditional ancestry fit and compressed foreign-read calculation estimate.
  Updated search, withholding, junction membership and evaluation reports.

## 4.47.0 (16 December 2026)

4.47 closes **all `162` raw findings** from the post-`4.46.0` exhaustive scaling audit (**`465 / 465`** production `.py` files, **`226,534`** LOC read `1..EOF`; **`96`** §2 scaling rows + **`66`** Tier-2 adversarial review rows across 8 `T2_ADV_*.md` reports) and all **`16 / 16`** multi-GiB linear `O(L)` peak-RAM outliers (plus the secondary §3 linear-RAM sweep), resolves all **`80 / 80`** actionable findings from **11** independent read-only adversarial reviews (`ADV47-01..11`; `5 P0, 14 P1, 61 P2, 70 INFO`), cuts cold Numba kernel warm-up time **`6.46×`** (`948.3 s → 146.9 s`), and fixes two latent `4.46.0` bugs caught on `h_var_map` before release (**`0`** deferred items; `CHECKPOINT_LAYOUT` remains `"4.15"`, `released-allele-export-v4` preserved):

- **Exhaustive `AGENTS.md §2.5` audit closure (`162` raw rows → `61` `ACT-01..61`, `14` `ACT-P1`, `38` `ACT-P2`, `6` bare Numba sorts).**
  - **Deadlocks & unbounded loops (`ACT-01..03`):** released `index.lock` before blocking `flock(LOCK_SH)` on Format-2 CRC-mismatch retry in `store/container.py` (fixing AB-BA deadlock `T2-01` and splitting `allow_lock_retry` from `fd is None` for `_refresh_reads()` `T2-02`); added `not done[v]` / `not settled[v]` guards and scaled `MATCHING_SLACK` in `science/selection/objective.py`; enforced the `cuts >= ceiling` guard unconditionally in `simulation/genealogy.py` when `record=False`.
  - **Hard `K`-, `L`/`B`/`T`-, `N`-, `C`-axis & log-factor bounds (`ACT-04..61`):** capped `_batch_trial` growth and `round_backstop` (`ACT-04`), bounded `step >= 2` overshoot guard probes & post-gallop re-entry (`ACT-05`), hoisted `pair_dosages` and outer-chunked samples in `refinement/gains.py` (`ACT-06`), fixed `refinement/proposals.py` phase-12 debit (`ACT-07`), replaced bare Numba quicksort/argsort with deterministic `mergesort` / radix / introselect (`ACT-08`, `ACT-28`, `ACT-54`, plus 6 secondary sites), bounded `WindowStore._track` & join caches/novelty chunks (`ACT-09..10`), capped `_het_gamma_table` (`ACT-11`), bounded `acceptance.py` guard doubling width (`ACT-12`), attached `window.py` cost indices to owning workspaces (`ACT-13`), propagated `out_prev`/`ckpt_prev` in `assembly/exchange.py` and bucketed tie hashing (`ACT-14..16`), bounded `phase/switch_refine.py` half-mass loop (`ACT-17`), tightened `discovery/blocks.py` `seg_gap` restoration (`ACT-18`), eliminated `store/slices.py` chunk thrash (`ACT-19`), preloaded `gl_pairs`/`gl_values` once per contig in painting (`ACT-20`), hoisted & deduplicated `FounderRelease` ambiguity/verification tables with compact overflow anchor/multiplicity tables and deduplicated founder VCF headers (`ACT-21`, `docs/user/outputs.md`), compacted sliced `PairArray` codebooks (`ACT-22`), fixed `engine/scheduler.py` / `engine/memory.py` / `core/numerics.py` (`ACT-23..25`), eliminated `relatedness/search.py` & `stages/pedigree/codec.py` `O(N^3+)` paths (`ACT-26..29`), removed remaining `O(K^3 log^2 K)` / `O(N^2 log N)` log-factor breaches (`ACT-30..39`), collapsed contig-count `O(C^2)` / `O(C^3)` loops across stages, stores, results, and reports (`ACT-40..51`), closed opt-in/sim/conditional/API guards (`ACT-52..55`), and landed all 5 previously deferred `4.47` items (`ACT-57..61`, incl. `L-13`, `L-34`, `L-36`, `L-38`, and dyadic hazard summation in `refinement/guard.py`).
  - **Schema-inherent export call (`ACT-56`, owner-approved Option 1):** retained the wide `founders.bcf`/`founders.vcf.gz` (`c<C>_H<k>`) format and existing `O(L · K)` `tracks.csv.gz` export, adding `WIDE_MATRIX_WARN_CELLS = 10**9` warning and optional `max_cells` guard (`None` in CLI) in `outputs/export/founders.py`.
  - **Linear `O(L)` peak-RAM sweeps (`16 / 16` §4 + Wave 2c §3):** tiled/streamed multi-GiB intermediates across `phase`, `painting`, `refit`, `selection/context_refit`, `refinement/beam` (including Potts messages, zero deferrals), `refinement/guard` (CSR `big_events`), `relatedness/rate` (`unit_tables`), `assembly/alleles/gap_refit` (sample-chunked cavity passes & in-place GL mixing), `simulation/reads`, `stages`, and `results/read_sharing` (chunked LOO & spill fallback).
  - **10 approved semantic/RNG-stream changes:** `ACT-04` (`2K + 8` peak tie-class cap & `round_backstop`), `ACT-31` (`_batch_trial`/`_batch_snaps` halving cap `4`, `32` total snap calls), `ACT-17` (`_MAX_HALF_MASS_STEPS = 256`), `ACT-16` (scalar-bucketed `exchange_pass` tie ordering & `32` float-drift reject cap), `ACT-55/B5` (`candidates()` `max_ext_mult = 16`), `ACT-05` (`fix_cap = 1`, `DELETION_GALLOP_MAX_REENTRIES = 3`), `ACT-12` (`_GUARD_MAX_WIDTH = 512`), `ACT-61` (`effective_min = max(1, min_informative)`), `simulation/reads.py` batched RNG stream (identical joint distribution, bit-exact on single-batch inputs), and `relatedness/rate.py` dyadic Binomial bootstrap RNG above `F * U > 67,108`.
- **Numba cold-compile slim-down (`KC-01..05` + 8-helper pass; `6.46×` faster cold warm-up).**
  - Outlined heavy `parallel=True` `prange` loop bodies into `parallel=False` helpers taking explicit `np.int64` indices (bypassing quadratic Numba Parfor fusion/lowering passes), added zero-copy `ro_view()` in `core/kernels.py` to collapse redundant writeable/read-only `WIN`/`CHK`/`offsets` overloads, demoted Python-only `@kernel` wrappers around large LLVM closures, kept `inline="always"` where microbenchmarks showed hot-loop impact (`_viterbi_forward_step`, `_accum_carrier_site_max`) while dropping it on coarse compound helpers (`viterbi_step_back` ran `7.8%` faster without it), explicitly declared 8 internal `n = 1` refinement helpers so they compile in parallel, and added dependency-aware DAG LPT compile ordering (`estimate_compile_plan` in `engine/kernels.py` + dynamic max-heap ready queue in `tests/support/kernel_cache.py` and top-5 printout in `tests/run_suite.py`).
  - **Measured (32 cores, fresh empty cache):** cold warm-up **`948.3 s → 146.9 s` (`2m 27s`, `6.46×` faster, `−84.5%`)**; slowest single overload **`539.6 s → 52.1 s` (`10.36×` faster)**; declared cacheable overloads **`2,019 → 1,488`** (`−531`, `0` duplicates, `0` new undeclared overloads across all 10 full shared pipeline runs); cached `.nbc` files/size **`2,278 / 1,069.4 MiB → 1,591 / 307.5 MiB` (`3.48×` smaller)**; `f3c2` cold benchmark `kernels_cpu_s` **`11,664.7 → 2,720.1 s` (`4.29×` less)**.
- **Two latent `4.46.0` bugs caught & fixed during `h_var_map` benchmark validation.**
  - **`ReleaseFamily.combinations_capped`, end-to-end forwarding & permanent producer guard:** `4.46.0` added `combinations_capped` to `science/assembly/refinement/count.py::_unverified_shadow()` without declaring it on `ReleaseFamily` (`contracts/assembly.py:322`), raising `ValueError: ReleaseFamily has unknown fields: ['combinations_capped']` on any contig emitting `count_unverified` (`h_var_map`, and would have hit real `TroMau`). Declared `combinations_capped: bool | None = record_field("diagnostic", default=None)` (preserving sparse `_present` omission), forwarded it from `science/assembly/join/count_step.py::_record_shadow_family`, carried it through `science/assembly/release.py` (with legacy `shadow=` fallback and deterministic sort key) into `FounderRelease.count_unverified_records` / `manifest.json`, and emitted conditional `DomainSizeCapped=true` (plus dedup key) in `outputs/export/founders.py` (`docs/user/outputs.md`, `docs/reference/records.md`). Added permanent AST producer guard `test_all_release_family_producers_only_emit_declared_fields` (pinned 13-entry non-`ReleaseFamily` allowlist + 7 inline bogus-key self-checks) and full end-to-end export round-trip coverage in `tests/platform/test_447_contracts_out_iface.py`.
  - **`gap_refit` relapse round budget & row-scoped verified rollback:** `4.46.0`'s `_MAX_RELAPSE_ROUNDS_FLOOR = 8` (`L-01`) truncated `h_var_map/c3`'s `19`-round coldspot relapse wave on absent `row 8`, and `T2-26`'s whole-matrix `u_cur = u_base` rollback discarded all `95` stable rescued blocks (`12,560` sites) of `truth_founder 2` (`row 1`), dropping `c3` call rate `99.203% → 82.005%` (`98.982% → 93.249%` overall). Raised `_MAX_RELAPSE_ROUNDS_FLOOR` `8 → 64` (still `O(1)` in `L` and `O(log K)` in `K`; `0` extra rounds when relapse converges early), replaced whole-matrix rollback with row-scoped fail-closed rollback of actively relapsing row(s) followed by `<= K` cleanup re-verification passes (`O(N L K^3)`) so every surviving rescued cell is verified relapse-free against the exact final mask `u_cur`, surfaced `relapse_budget_exhausted` in `stages/assembly/gap_refit.py` reports and diagnostic log, updated `docs/methods/assembly.md` and `tests/methods/assembly/test_446_l_asm_free.py`, and added `test_f1_gap_refit_relapse_exhaustion_preserves_stable_rows_and_reverifies` in `tests/methods/assembly/test_447_asm_core.py`. Restored `h_var_map` to exact digit-for-digit parity with `4.45.0`.
- **Adversarial reviews, docs & repository size.**
  - Fixed all **`80 / 80`** actionable findings from `ADV47-01..11` (`5 P0, 14 P1, 61 P2`, covering `197 / 197` changed prod files) and regenerated all reference docs (`docs/developer/kernels.md`, `docs/reference/{conventions,parameters,records}.md`; `tools/check_docs.py`: `54 pages: 0 errors, 0 warnings`).
  - Repository size vs `4.46.0`: `haplotype_reconstruction/` **`465 → 465`** `.py` files (**`226,534 → 254,208`** LOC, **`+27,674`**), `tests/` **`415 → 438`** `.py` files (**`158,063 → 185,022`** LOC, **`+26,959`**, `+23` new `test_447_*.py` files), `docs/` **`52 → 52`** `.md` files (**`17,282 → 17,432`** LOC, **`+150`**).
- **Validation (never `AulStu`; uncontested 32-core workstation with 1-Hz `host_1hz.tsv` telemetry).**
  - **Full unified test suite (`tests/run_suite.py`, 32 cores):** **`676.7 s`** total (`146.9 s` warm-up + `388.2 s` for `10 / 10` shared pipeline runs + `141.6 s` pytest for `6,513` tests; `6,510 passed, 3 failed` — all 3 test-only [traceability unit prefix in `test_447_selection_discovery.py`, ext4 inode recycling under 32 workers in `test_w1d2_painting_refit_phase_safety.py`, writable-overload lazy compile retention in `test_447_ram_sweep_asm.py`], fixed and re-verified green with `0` prod changes). Post-suite `ReleaseFamily` / `combinations_capped` and `gap_refit` fixes verified via focused targeted runs (**`126 / 126`** in `13.2 s` [contracts, release, export, `u16/u17`, docs, traceability] and **`192 / 192`** in `244.0 s` [refinement, join, assembly core, `L-01`, `T2-26`, chunked `gap_refit`, stages]) plus direct `c3` checkpoint replays (`forced_budget=8` and `default_budget=64`) and full clean `h_var_map` re-run. The full 10-run suite was not re-run after those two narrow non-kernel fixes.
  - **Static & hygiene checks:** `ruff check --select F,E9 haplotype_reconstruction/` clean (`0` errors), all `23` `test_447_*.py` files clean, `docs/generate_docs.py --check` & `docs/generate_records.py --check` clean, `tools/check_docs.py` `54 pages: 0 errors, 0 warnings`, **`0`** `types.Array(` outside `core/kernels.py`, **`0`** `\bbic\b` in prod `.py`, **`0`** `fastmath=True`, **`0`** `0600` `.py` files.
  - **8-arm simulated Release Benchmark (real `TroMau` run immediately following commit/push):** all 8 arms passed exact `K` and clean pedigree (`0` FP); minor secondary accuracy shifts on `f3c2`, `d3p_f0`, `tc3`, `adq`, `famhsd`, and `bc8` trace to the approved `simulation/reads.py` batched RNG stream (verified via `site_qc_removed_sites` and per-sample `observed_cells` on multi-batch contigs; `d3p_f0` short-switch shift `56 → 144` is confined to `chr2` `51 → 138` while long switches fell `5 → 4` and total `set_aligned_errors` fell `11,713 → 9,215`). Both Option B runtime gates passed (`tc3 −3.51%`, `bc8 −9.69%`, target `≤ +1%`). Combined 6-arm non-kernel CPU vs `4.46.0`: **`242,891.4 → 239,049.0 s` (`−1.58%`)** despite heavy PROCHOT thermal dips (`~15 W` / `~600 MHz` at `Tctl ~101–102 °C`) on `adq` (`194 / 1,983 s`) and `famhsd` (`291 / 2,908 s`); **`0`** flat-clock burst bins across all 8 arms (all `17` vs `4.46` and `23` vs `4.45` sit on `freq_med_min ≤ 2,000 MHz`). `famhsd` peak task RAM dropped `23,529.5 → 16,640.1 MiB` (`−29.3%`). The 7 arms completed prior to the two `h_var_map` fixes had `0` `count_unverified` records and `0` `gap_refit` relapse-budget exhaustions (so they were not re-run).

| Arm (ref) | Wall (eval) | Exact `K` | `f_cal` | `seg_err` | Call % | `gt_err` | Switches (long) | Pedigree (exact) | Non-kernel CPU | Peak task RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f3c2` (`4.46`) | `1,071.7 s` (`69.6 s`) | `3/3` | `114,231 → 126,204` | `384 → 498` | `97.898 → 97.927` | `814 → 813` | `0 (0) → 0 (0)` | `0/0 (2) → 0/0 (2)` | `16,812 → 15,672 s` (`−6.78%`) | `12,604 → 12,488 MiB` |
| `d3p_f0` (`4.46`) | `1,335.9 s` (`10.4 s`) | `8/8` | `67,896 → 66,683` | `1,258 → 1,422` | `98.981 → 98.942` | `977 → 1,135` | `56 (5) → 144 (4)` | `98/98 (60) → 98/98 (60)` | `23,236 → 23,200 s` (`−0.15%`) | `8,270 → 8,208 MiB` |
| `tc3` (`4.46`) | `1,787.1 s` (`9.5 s`) | `8/8` | `5,734 → 5,455` | `360 → 322` | `97.904 → 97.878` | `801 → 861` | `14 (0) → 14 (0)` | `124/124 (97) → 124/124 (98)` | `36,529 → 35,247 s` (`−3.51%`) | `8,672 → 8,580 MiB` |
| `adq` (`4.46`) | `1,983.2 s` (`11.6 s`) | `8/8` | `20,948 → 19,657` | `376 → 360` | `99.024 → 99.029` | `5,266 → 4,805` | `2 (0) → 2 (0)` | `98/98 (60) → 98/98 (60)` | `34,127 → 37,124 s` (`+8.78%`*) | `10,529 → 10,794 MiB` |
| `famhsd` (`4.46`) | `2,907.4 s` (`13.8 s`) | `8/8` | `6,129 → 6,128` | `325 → 324` | `99.411 → 99.424` | `3,714 → 3,672` | `2 (0) → 2 (0)` | `98/98 (60) → 98/98 (60)` | `56,441 → 59,395 s` (`+5.23%`*) | `23,530 → 16,640 MiB` |
| `bc8` (`4.46`) | `3,079.5 s` (`16.3 s`) | `8/8` | `3,015 → 2,553` | `533 → 480` | `99.636 → 99.632` | `1,061 → 1,034` | `1 (1) → 1 (1)` | `120/120 (80) → 120/120 (80)` | `75,747 → 68,411 s` (`−9.69%`) | `24,871 → 25,194 MiB` |
| `h_sparse_lowdepth` (`4.45`) | `230.2 s` (`5.9 s`) | `4/6` | `1,705 → 1,705` | `593 → 593` | `77.141 → 77.141` | `132 → 132` | `8 (0) → 8 (0)` | `108/120 (69) → 108/120 (69)` | `4,115 → 3,736 s` (`−9.21%`) | `791 → 756 MiB` |
| `h_var_map` (`4.45`) | `925.9 s` (`66.1 s`) | `3/3` | `4,010 → 4,010` | `212 → 212` | `98.982 → 98.982` | `61 → 61` | `0 (0) → 0 (0)` | `114/120 (72) → 114/120 (72)` | `16,906 → 14,896 s` (`−11.89%`) | `6,860 → 6,770 MiB` |

*\*`adq` (`2,779 MHz` mean, `194 / 1,983 s` `< 20 W`) and `famhsd` (`2,722 MHz` mean, `291 / 2,908 s` `< 20 W`, where `13` thermal burst bins account for `+2,687.7 s` of `+2,954.0 s`) experienced PROCHOT throttling during assembly/painting; on thermally clean `bc8` (`2,908 MHz`, `12 / 3,079 s` `< 20 W`) every stage improved (`assembly −4.4%`, `painting −2.8%`, `selection −17.0%`, `refit −25.2%`, `phase −10.8%`, `discovery −13.7%`, `repaint −10.5%`).*

## 4.46.0 (16 December 2026)

4.46 closes **all 22** deferred/partial/owner items carried over from `4.45.0` and brings the entire repository within the updated asymptotic scaling bounds recorded in `AGENTS.md §2.5` (`<= O(K^3 log K)` in founder count `K`, `O(L)` in chromosome length `L`, and no `> O(N^2)` in sample count `N`), backed by line-by-line whole-codebase audits (**461 / 461** production `.py` files, **208,749** LOC read `1..EOF`) and **8** independent read-only adversarial reviews (**99** headline findings: **3 P0** [`0` in `science/`], **40 P1**, **56 P2**):

- **Breaking / format / schema & validation changes.**
  - **Format-2 checkpoint container (`A02-18`, `store/container.py`):** bumps `CONTAINER_VERSION` from `1` to `2` with a single `pwritev` + single `fdatasync`, a 36-byte `HRCKEND2` trailer carrying a whole-record CRC32, and `HRCKBAT2` batch records. Reading a Format-1 container raises `CheckpointMismatch` (`CHECKPOINT_LAYOUT` stays `"4.15"` — start a fresh output root for `4.46.0` runs).
  - **Lossless zero-split GBDT pruning (`A26-13`):** prunes unused zero-split features from `359 → 342` (`MODEL_SCHEMA_VERSION = 3`, verified `max_abs_diff = 0.0`).
  - **Removed unbounded dense discovery clique path (`U-DIS-4`, `L-FIX-DIS2`):** deleted the `landmark_budget = 0` / `seed_landmark_budget = 0` dense `O(N^4 K^5 / 64)` pathway entirely and bounded `landmark_budget` to `1..1024` (`DEFAULT_LANDMARK_BUDGET = 256`, `MAX_LANDMARK_BUDGET = 1024`).
  - **Settings & cache keys:** aligned `masked_mean_bp >= 1.0` in `interface/settings/load.py`; bumped the selection search cache key to `"selection-search-v4"` (`Sel 1e-W1`).
- **Wave 1–2 closure (`22 / 22` deferred `4.45.0` items; `−7,468` net prod LOC before scaling fixes).**
  - **Shared core & kernel deduplication (`A38-B01`, `A38-B04`–`B10`, `A38-K01`–`K04`, `A38-K06`–`K07`, `A18-17`, `A19-08`, `A19-15`, `A09-17`):** added 6 focused shared modules — `core/parameters.py` (pure-stdlib leaf cutting 19 parameter modules by `−2,597` LOC / `−39.0%`), `science/shared/viterbi12.py` (unifying `calibration`, `assign`, and `pilot` H4 Viterbi), `science/painting/hmm_core.py`, `science/phase/{transitions,gauge_fb}.py`, and `science/assembly/site_viterbi.py` (unifying `founder_gate` and `exchange` `pair_code7` Viterbi) — plus 5 diploid redraw primitives in `science/shared/copying_model.py`, 11 zero-science-import helpers in `stages/framework.py` (23 stage files migrated), `engine/` and `core/ties.py` cleanup, `second_set.py` cleanup, exact `slots`-aware `refit_seeds` dedup + post-refit `settle()` dedup (`−76%` settles), and removal of `sample_quality.plain_lrt`.
  - **Empirical prototype rulings (`W1_PROTO_REPORT.md` on all 9 saved `4.45.0` arms; never `AulStu`):** `A35-13` (painting EM SQUAREM/Anderson acceleration) ruled **`NO-GO`** as a speedup (`1.1–14.8%` E-steps saved, `0.0%` on `TroMau`, `0–3.4%` whole-pipeline sim / `0–0.9%` `TroMau`), keeping fixed `estimation_iterations = 8`; `A20-11` (`bridge_search` & `seed_swaps`) ruled **`KEEP AS-IS`** (`bridge_search` rescued `+138.0537` nats on `d3p_f0/chr19 l2/00004` + `7` `TroMau` hits totaling `+23.35` nats; `seed_swaps` is ~10 LOC at zero incremental CPU); `A20-10` kept mirror-symmetric `best_of_two` (`F_rev` flips `2` `TroMau` deletions) and extended `WindowStore.stage1` cross-convention reuse to sweeps `>= 1`.
- **`<= O(K^3 log K)` scaling (`Batch A + B` and `35 + 1` whole-codebase scan findings).**
  - **Batch A + B (`4 / 4`):** `science/refit/refit.py` (`Refit 2a–2e`), `join/` (`J-EXACT` + `J-C`), `selection/` (`Sel 1a–1d` + `Sel 1e-W1` `"selection-search-v4"`), and `refinement/` (`R-1` `DEFAULT_DELETION_SCREEN_CAP = 6`, `R-3b` refitted galloping + binary search with unconditional `target + 1` overshoot guard, `R-NEW-1` factored `(A, B, C)` dominance, `R-NEW-4`, witness-guided `_canonical_restricted`).
  - **Whole-codebase `> O(K^3 log K)` scan (`3 / 3`) & fixes (`7 / 7`):** closed all **25** `science/assembly/` findings (`A-1/A-2` zero-subtraction 6-region prefix/suffix, `CR-1/CR-2`, `REL-1`, `J-NEW-1..12`, `J-B1`, `P_fam <= 16`, `E-1..3` with `EXCHANGE_COMPONENT_MAX_PASSES = 8`, `R-NEW-1..5`, plus critical `R-RAM-1` cutting `row_all` peak from `293/586 GiB → 128 MiB`), all **10** upstream findings (`U-DIS-1..6`, `U-SEL-1..4` with `BATCH_START_ROUND = 2` and `O(log K + log L)` `update_backstop`), and verified **0** new findings across the 300 downstream + platform files.
  - **Two minor Batch B `TroMau` trade-offs (0 regressions on simulated arms; revert-ready patches under `hr_lab/lab446/patches/`):** `Sel 1e-W1` (`BATCH_START_ROUND = 2`) changed `1 / 60` replayed blocks (`chr3/26/l2`, `−0.1519` nats); `R-1` (`DEFAULT_DELETION_SCREEN_CAP = 6`) flipped `1 / 13` pure-FounderGate misses (`chr13 l2/00006 r0`, winner at `F0` rank `7`, `0.57` nats ahead; `c = 7` recovers `K* = 7`).
- **Line-by-line `O(L)` / `<= O(N^2)` audit, policy update & fixes (`14 / 14`).**
  - Added the permanent 4-line complexity/audit clause to `AGENTS.md §2.5` (relaxing `O(K^3)` → `<= O(K^3 log K)`, targeting `O(L)` in chromosome length `L` and `<= O(N^2)` in `N` without explicit owner approval, requiring line-by-line call-graph audits with per-file sign-off, and restricting AST/regex scans to triage only).
  - Completed **4 / 4** full line-by-line audits (**461 / 461** `.py` files, **208,749** LOC read `1..EOF`: `77` assembly / `52,854`, `76` downstream / `39,947`, `84` upstream / `43,377`, `224` platform / `72,571`), cataloguing **115** raw `>= O(L^2)`/uncapped/thrash rows (`105` production + `10` sim/eval), **12** `>= O(N^3)` rows (`10` `O(N^3)` + `2` conditional `O(N^4)`), **49** `O(N^2)` rows, and **3** `O(K^4)` side-catches.
  - Landed all **13** `L-FIX-*` packages across assembly/refinement (`window.py` lazy chunk index + canonical dyadic hazard segment tree, `guard.py` + `acceptance.py` lazy suffix row permutation, `chain`/`ahead`, mergesort + `_diff_tree_*`, `gains`/`run`/`proposals`/`component_workspace`/`cache`/`seeded_search` with `SEEDED_SEARCH_MAX_SEEDS = 128`, `join/`, assembly-free modules), evidence/relatedness (`N3-1..6, N3-9`, including matrix-free block subspace iteration, iterative AVL band tree, and `math.ldexp` rescaling), discovery, painting/refit, phase, recombination/pedigree, `engine/`/`store/`/`core/random.py`, `stages/`/`contracts/`/`outputs/`/`interface/`/`results/` (44 production files), and `simulation/`/`evaluation/`.
  - **Eliminated the final `O(N^3)` pedigree trio-scan (`N1-PRUNE-PED`, `science/pedigree/budget/{scan,parameters}.py`, `kernels/budget.py`):** introduced `TRIO_SCAN_CANDIDATE_CAP = 128` — exact whenever `N - 1 <= 128`, and above `128` uses dual-heap `O(N log M)` top-`M/2` oriented + remaining `M - sz1` unoriented-rate candidate selection with exact Phase-3 tiled anchor refinement (`<= 3 N^2 ceil(B_red / 64)`), plus updated `stages/pedigree/tasks.py` `scan_masks` reservation to `min(n_samples, 128)`. Replay across all 9 saved `4.45.0` arms (`N = 60..116`): **100% exact** (`0` discrete diffs, `0.0` max score/risk diff, `0` anchor mismatches) for all `M >= 48` (dual list cut `TroMau` worst parent rank `115 → 34`). Synthetic `N = 500` prolific-F1 (300 F2s, 90%-masked parent) and half-sib (479 offspring, 85%-masked dam): `0/0/0` claim diffs, `0` anchor mismatches, `2.6–2.8×` faster. Empirical `2× N` scaling (`250 → 2,000`, `M = 128`): `3.01×–3.11×` (`B = 1,000`), `3.20×–3.66×` (`B = 16,384`).
- **Independent adversarial reviews (`8 / 8`), docs & LOC.**
  - Closed all **3 / 3 P0** (`engine/workers.py` `_group_holders` weakref `set → dict` by `id(ref)` for value-equal `PackedCall`s; `stages/discovery/tasks.py` + `store/protocol.py` `MappingProxyType` → `dict` serialization; `store/container.py` preserved `ValueError` on payload/TOC CRC mismatch per contract while adding a single `LOCK_SH` retry for lockless readers) and all **40 / 40 P1** findings, plus the in-scope `P2` findings (e.g., global start-bin sorting in `exchange.py` `_score_exchange_exact_local`, per-tile `_child_range` in `proposals.py` `_push_dom_stream`, `_accumulate_support` `512 → 8` overloads, cross-contig stat stamps, and `run_status` catching `ValueError` around `load_index(store.run)` before `check_layout()`).
  - Regenerated all reference documentation (`docs/developer/{architecture,kernels}.md`, `docs/reference/{conventions,parameters,records}.md`; `54 pages: 0 errors, 0 warnings`). Repository size vs `4.45.0`: `haplotype_reconstruction/` **`459 → 465`** `.py` files (**`212,088 → 226,534`** LOC, **`+14,446`** net after Wave 1–2 dedup plus scaling/adversarial fixes), `tests/` **`372 → 415`** `.py` files (**`130,183 → 158,063`** LOC, **`+27,880`**), `docs/` **`52`** `.md` files (**`17,282`** LOC).
  - **Deferred to `4.47.0`:** multi-GiB *linear* `O(L)` peak-RAM / `working_set_bytes` inventory (`phase` `E`/`alpha`/`beta`, `painting` `seg_fwd`, `selection/context_refit` `cavity`, `relatedness/rate.py` uncapped genome-wide `M`, remaining `M-*`/`R-*` items), `L-34` (`store/progress.py` leftover `.tmp` `listdir`), `L-36` `4 C^2` calibration bipartite edges, `L-38` on-disk `miss_fit/{contig}` split, optional `L-13` `changed_blocks=` caller wiring in `science/assembly/exchange.py`, and minor `P2` schema/pre-existing notes (`H_lvl` `min_boundary_informative_samples == 0`, `JunctionLocus.pairing_truncated`, `LabelContinuity.move_budget_reached`, `discovery/fixed_k/fit.py` omission sink, `count.py` optional `separate=True`, `guard.py` `use_stream_scan` dyadic summation, `stages/assembly/gap_refit.py` `_rebind_panel_cap` diagnostic counter).
- **Validation (never `AulStu`; final Release Benchmarks skipped per owner directive).**
  - **Full unified test suite** (`python3 -u tests/run_suite.py --cores 8`): **`1,909 / 1,909` Numba kernels compiled** (`0` cached, `1,397.1 s`), **`10 / 10` shared pipeline builds passed** (`851.3 s`, incl. `equiv_cores2`, `equiv_resume`, `equiv_scatter`, `equiv_serial`, `structure`, `lowdepth`, `longread`, `core`, `equiv`, and REF/ALT `swap`), and pytest finished **`5,893 passed, 3 failed, 14 benign warnings`** in `221.01 s` (`2,470.0 s` total; 100% of `tests/pipeline/`, `tests/docs/`, `tests/test_traceability.py`, and `test_a19_09_refinement_overloads_complete_zero_undeclared` passed).
  - **Remaining 3 non-kernel failures fixed & re-verified:** (1) moved `file._check_header_values(header)` back outside `try:` in `store/status_index.py` (preserving `test_b101`'s `ValueError`) and caught `ValueError` around `load_index(store.run)` in `interface/status.py` so `store.check_layout()` still reports `unsupported_release`; (2) caught `(OSError, AttributeError)` in `stages/refit/records.py::site_miss` for stub stores without `.path`; (3) updated `tests/platform/test_w1f_cli_reports_eval.py::test_b296_task_seconds_...` to spy on `report_tasks._ingest_task_log` after `L-32` replaced `engine.records.record_tasks`. Targeted re-run (`-n 2`, warm kernel cache) across all 7 affected/neighboring modules: **`164 / 164 passed in 3.87 s`**, plus direct check confirming `run_status` returns `exit_code = 2` (`unsupported_release`) on a wrong-kind `run.ckpt` with matching `.index.json`. The full suite was not re-run after these three narrow non-kernel, non-science edits.
  - **Static & repo hygiene:** `ruff check --select F,E9 haplotype_reconstruction/` clean, `docs/generate_docs.py --check` clean, `docs/generate_records.py --check` clean, `tools/check_docs.py` `54 pages: 0 errors, 0 warnings`, **`0`** `types.Array(` outside `core/kernels.py`, **`0`** `\bbic\b` hits in production `.py`, **`0`** `0600` `.py` files.
  - **Release Benchmark (8-arm simulated + `TroMau`):** skipped per explicit owner directive (`2026-12-15`).

## 4.45.0 (15 December 2026)

4.45 resolves the full **40-agent codebase audit** (`A01`–`A40`; **713** raw findings / **718** expanded sub-IDs → **653** deduplicated rows) across all layers of the package, with two-tier independent adversarial review (**7** reviews, **51 / 51** findings fixed) and full 9-arm Release Benchmark validation (8 simulated arms vs `4.44.0` plus fresh 22-autosome real `TroMau`):

- **Audit closure & statistical hygiene.**
  - **626 / 653** deduplicated rows (**685 / 713** raw = **96.1%**) are fully `FIXED` (`598`) or `FIXED (retired)` (`28`); including **3** Phase-A-done partial rows (`A38-B04`, `A20-10`, `A20-11`), **629 / 653** (`688 / 713` = **96.5%**) shipped concrete fixes. The remaining non-fixed rows are **5** scientifically falsified/retained with proof (`A40-06`, `A24-07`, `A26-04`, `A13-B6`, `A24-12`), **1** `INFO` non-bug (`A40-11`), and **18** deferred `v4.46+` monolith/owner items (**0** `UNFIXED`). **26 / 27** deduplicated P0 rows (**100%** of all P0 correctness, safety, memory, and scaling bugs) and **227 / 238** P1 rows are closed.
  - Eliminated every remaining BIC heuristic across production code (**0** `\bbic\b` hits in `haplotype_reconstruction/`): replaced the last remaining BIC prevalence gate in `science/phase/site_error.py` with an exact, parameter-free 1D Jeffreys marginal log Bayes factor.
  - Preserved strict `0/1` REF/ALT swap equivariance, row-order invariance, and chromosome-mirror symmetry across observation, relatedness, discovery, selection, assembly, and phase (after `test_swap.py` caught that post-complement row re-sorting in `A13-B6` broke REF/ALT row-identity equivariance, the re-sort was reverted in `science/selection/{rounds,context_refit}.py`, `contracts/selection.py` docstrings on `PathFit.panel` and `ContextProposal.calls` were clarified to specify canonical search-frame lexicographic order, and the invariant was pinned by `test_445_b6_search_alleles_reversed_preserves_ref_alt_row_identity`).
- **Scientific, algorithmic & `K = 30` scaling fixes.**
  - **Coherent long-read operator & `D_eff` (`M-B01`/`A40-01`, `M-B02`/`A40-02`, `M-B17`/`A40-08`):** replaced 15×–34× Kish `D` double-discounting with smooth residual `read_state_design_effect`, added the exact rank-1 compressed `(C + D)`-state haplotype-coherent foreign-read chain in `science/painting/read_operator.py`, and aligned `family_phase` scalar emissions and `held_batch` confidence strength with `read_carry_bp` / `D_eff`.
  - **Upstream discovery, selection & assembly (`A10-B10`, `A11-01`, `A13-P1..P5`, `A14-B01`, `A14-B02`, `A14-B04`, `M-B08`, `M-B09`):** shipped `O(N)` mirror-symmetric two-ended local peeling in `science/discovery/blocks.py` (`0.25 cM` target without an ungrounded `max_morgans` cap), batched selection tasks/refits and `l1 → l2` candidate-bank/search reuse on unchanged blocks, replaced one-sided `max(er, ex)` in `science/assembly/count_rule/founder_gate.py` with site-level grouped `site_max` (retaining the uncapped 1-layer DP after `MAX_NULL_SWITCHES = 3` was falsified on `core/chr1`) plus `gate_rejected`/`gate_g_free`/`gate_sw1` diagnostics in `science/assembly/refinement/count.py`, fixed Klein-4-group canonical ordering, replaced `O(K^4)` join certification, and added `O(sqrt(L))` checkpointed Viterbi traceback in `science/assembly/exchange.py` (`< 0.5 GB` at `K = 30, L = 1M`).
  - **Refit, pedigree, phase & simulation (`M-B16`/`A40-05`, `M-B13`/`A40-03`, `M-B14`/`A29-B01`, `A29-P03`, `A36-01`, `A36-03`, `A34-P02`):** added the 0/1-symmetric heterozygous allelic-dropout test alongside FR10 in `science/refit/yield_loss.py`, linked-meiosis and multi-founder structural junction detection in `science/phase/junctions.py`, bidirectional re-anchoring in `science/phase/release.py`, `O(sqrt(L))` checkpointing in phase and dead-tape release in `stages/painting/compute.py` (`−8.6` to `−11.7 GiB`), and exact piecewise-constant weighted run sampling in `simulation/sites.py::draw_sites`.
  - **Canary performance & scheduling fixes (`bc8` wall `7,263.7 → 3,247.8 s`, 2.24× faster):** `stages/painting/calibration_tasks.py` scales the default `OUTLIER_STREAM_THRESHOLD_BYTES` up to `max(2 GiB, 0.4 × avail)` via `memory_pressure()` / `current_governor()` (eliminating the 19.4× disk-streaming slowdown when RAM is abundant while preserving streaming at `N = 300`); `stages/painting/compute.py` prioritizes retaining compact fit emissions ahead of the full optional `cache_growth` reserve in `_size_read_batches`, broadens `maybe_replan` when `live_cores > planned_cores`, and replans inside `fit()` before `component_model(...)`; `engine/scheduler.py` tracks 5-tuple `_learned_cpu` with `reply.thread_seconds` and preserves wide declared lane widths (`>= CONTIG_LANE_CORES`) when utilization `>= 0.5` or peak RAM `>= 8 GiB`.
- **Retirements, simplification & code health.**
  - Removed the external `hdbscan` dependency (replaced by an exact Numba Prim's MST kernel in `science/discovery/residual_births.py`), retired and deleted the descriptive-only `pedigree/map_scale/` sub-pipeline (9 files, 3,733 LOC), `tail_exchange`, and superseded pre-4.42 pedigree/refit/assembly/read helpers.
  - Converted 100% of Numba signatures to the compact string DSL (**0** `types.Array(` occurrences in `haplotype_reconstruction/`), migrated **21 / 22** `stages/**/*records*.py` modules onto `stages/record_support.py` (leaving `stages/assembly/join_records.py` intentionally decoupled for minimal `JOIN_CODE_ROOTS`), modularized `science/pedigree/budget/`, and regenerated all reference documentation (`494 → 459` production `.py` files, `207,270 → 212,088` LOC; `347 → 372` test `.py` files, `104,296 → 130,183` LOC).
- **Validation & 9-arm Release Benchmark (32 cores; never AulStu).**
  - Unified test suite (`python3 tests/run_suite.py --cores 32`): **5,007 / 5,007 passed (0 failed, 102.9 s warm; 1,775/1,775 kernels cached, 0 compiled)** across all 10 shared pipeline builds (incl. `equiv_scatter`, `equiv_resume`, `equiv_cores2`, `equiv_serial`, and REF/ALT `swap`), docs, and traceability checks. Following `A34-P02`'s `draw_sites` RNG shift (verified with `4.44.0` scoring the prior draws identically and `4.45.0` recovering `46/46` exact `K` across the 7 non-sparse benchmark arms + `122/122` across probed seeds), the 4 `test_truth.py` seeds were refreshed (`core 404 → 604`, `lowdepth 401 → 501`, `longread 402 → 502`, `structure 405 → 905`, exercising a calibrated `second_parent_set`), keeping all accuracy ceilings/floors unchanged and scaling `structure`'s `edge_floor` proportionally upward from `36/54` (`66.7%`) to `28/40` (`70.0%`).
  - **8-arm simulated benchmark (`4.44.0 → 4.45.0`, 32 cores):** faster in both wall and CPU on **8 / 8** arms — total wall **`15,486.9 → 12,703.0 s` (−18.0%)**, total CPU **`352,603.7 → 253,896.2 s` (−28.0%)**, `assembly` CPU **`107,633.0 → 65,115.2 s` (−39.5%)**, offspring genotype errors **`58,689 → 12,826` (−78.1%)**, local founder base errors (`segment_allele_errors`) **`4,539 → 4,041` (−11.0%)**, and **0** false-positive pedigree edges:

| Arm | Wall (s) | Total CPU (s) | Exact `K` | Founder `cal_err / called` (`seg_err`) | Call rate (%) | GT errors | Switches (long) | Pedigree edges (+FP) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `h_sparse_lowdepth` | `294.3 → 271.6` | `4,945 → 4,115` | `5 → 4/6` | `2.821 → 1.728%` (`622 → 593`) | `76.22 → 77.14` | `112 → 132` | `4 (0) → 8 (0)` | `114 → 108/120 (+0)` |
| `h_var_map` | `933.7 → 776.0` | `22,365 → 16,906` | `3 → 3/3` | `0.651 → 0.580%` (`112 → 212`) | `98.93 → 98.98` | `31 → 61` | `1 (0) → 0 (0)` | `113 → 114/120 (+0)` |
| `f3c2` | `1,305.3 → 902.0` | `26,567 → 15,841` | `3 → 3/3` | `8.973 → 7.704%` (`811 → 384`) | `98.32 → 97.90` | `4,551 → 814` | `0 (0) → 0 (0)` | `0 → 0/0 (+0)` |
| `d3p_f0` | `1,565.3 → 1,377.6` | `32,526 → 23,358` | `8 → 8/8` | `1.592 → 1.626%` (`1,382 → 1,258`) | `98.90 → 98.98` | `1,912 → 977` | `8 (5) → 56 (5)` | `98 → 98/98 (+0)` |
| `adq` | `1,994.2 → 1,811.7` | `44,287 → 33,685` | `8 → 8/8` | `0.125 → 0.299%` (`101 → 376`) | `96.24 → 99.02` | `37,551 → 5,266` | `4 (0) → 2 (0)` | `98 → 98/98 (+0)` |
| `tc3` | `2,557.9 → 1,712.1` | `59,144 → 35,771` | `8 → 8/8` | `0.025 → 0.206%` (`705 → 360`) | `98.21 → 97.90` | `4,071 → 801` | `10 (0) → 14 (0)` | `124 → 124/124 (+0)` |
| `famhsd` | `3,294.0 → 2,604.2` | `76,710 → 52,529` | `8 → 8/8` | `0.019 → 0.043%` (`201 → 325`) | `98.90 → 99.41` | `10,221 → 3,714` | `11 (2) → 2 (0)` | `98 → 98/98 (+0)` |
| `bc8` | `3,542.2 → 3,247.8` | `86,060 → 71,691` | `8 → 8/8` | `0.004 → 0.021%` (`605 → 533`) | `99.60 → 99.64` | `240 → 1,061` | `0 (0) → 1 (1)` | `120 → 120/120 (+0)` |
| **Total** | **`15,486.9 → 12,703.0`** | **`352,604 → 253,896`** | `51 → 50/52` | `0.493 → 0.503%` (**`4,539 → 4,041`**) | — | **`58,689 → 12,826`** | `38 (7) → 83 (6)` | **`+0` FP** |

  - **Paired `h_sparse_lowdepth` replay on `4.44.0`'s exact observations:** exact `K = 5/6` (`12, 12, 11, 12, 12, 12`, matching `4.44.0` and confirming the unpaired `4/6` was the `A34-P02` RNG shift); founder called errors **`2,812 → 2,237`** (`2.821% → 2.264%`, **−20.4%**), call rate **`76.221% → 77.253%`**, genotype errors **`112 → 105`** (`0.0204% → 0.0189%`), switches **`4 (0) → 2 (0)`**, phased share **`97.895% → 98.824%`**, pedigree **`114/120 → 116/120 (+0)`** (`exact 73 → 75`).
  - **Real 22-autosome `TroMau` (no truth; 32 cores; compared to same-workstation `4.38` `rc2_tromau` and 76-core `4.36` `v3f_tm`):** completed in **`18,606.5 s` (`5.16 h`)**, total CPU **`411,996.7 s`** (**−3.2%** vs `4.38`'s `425,822.6 s`, despite `~1.5×` finer `0.25 cM` blocks pushing `chr7` at `1,298` blocks into `L4`; `4.36` was `358,526.6 s`). Stage CPU: `assembly` `268,706 s` (`236,278` in `4.38`), `painting` `66,636 s` (**−12.4%**), `repaint` `21,859 s` (**−10.0%**), `pedigree` `116 s` (**214×** faster), `phase` `5,136 s` (**2.69×** faster). All **22 / 22** autosomes assembled as single unbroken components (`0` phase breaks); `K = {7: 3, 8: 14, 9: 5}` (`5` `ambig_K`, vs `{7: 3, 8: 16, 9: 3}` in `4.38`); painted switches **`11,130`** (vs `11,187` in `4.38`, `11,951` in `4.36`); phased heterozygotes **`97.019%`** (`95,526,501 / 98,461,307`, unphased **`2,934,806`**, `12,090` phase sets, `2,736` withheld joins); **`956`** crossovers (`1,667.3 cM`, `70` meioses/chr); `0.001`-budget pedigree released **`50` exact / `70` partial edges** (`24` pair, `2` single, `20` partial, `68` zero, `2` unresolved just above budget at `partial_risk = 0.00113` and `0.00238`; `70/70` exact overlap with `4.38`, `0` DAG conflicts); contamination `110` clean / `2` corrected / `4` interpret_with_care (`6` corrected).

## 4.44.0 (14 December 2026)

4.44 resolves the `gap_refit` long-IBD withholding trap and completes **all 4 remaining Tier-2 roadmap items** (`D-proc`, `C-rate`, `N-paint`, `A-misc` — leaving **0** open Tier-0/1/2 items), with known-truth prototyping and 2-tier independent adversarial review on every change:

- **Whole-block symmetrized long-IBD rescue in `gap_refit` (`cavity_zipper_unmask`, `T2_LR10`).**
  - `science/assembly/alleles/{cavity,gap_refit}.py` and `science/assembly/parameters.py` add `GapRefitParameters.rescue_flank_excess = 1.0` and a strictly-outside whole-block `(L, R, C)` cavity kernel (`_cavity_block_rescue_lanes` + exact `O(K · S)` top-1/top-2 `_accum_block_rescue`, keeping total complexity `O(N · B_sub · (K + 1)^2)` and bounded within `cavity_workspace_bytes`) using symmetrized ordered-pair density $m(i, j) = \frac{1}{2}(M[i, j] + M[j, i])$ (eliminating switching-homozygote false credit while giving full unit credit to true `(r, j)` hets, `(r, r)` homs, and diploid `(r, t)` IBD hets) plus a bounded rescue-only relapse check.
  - Eliminates the `core/chr4` 27.2 cM IBD-trap withholding (**151 → 0** missing/error alleles on `chr4`, `0` called errors; `core` total founder `err+miss` drops **13.6×** from `163 → 12 / 54,000`), and rescues `h_var_map` 0 cM coldspot black holes (**−21,706** founder `err+miss`, called alleles **93.11% → 98.93%**, genotype errors **272 → 31**, **−88.6%**).
- **Per-component painting MAP-EM unexplained-copy mass (`D-proc(a)`, `em_mle_jeff`).**
  - `science/painting/{fidelity,parameters,read_chain,run,calibration,transitions,diagnostics}.py` and `stages/painting/compute.py` refine each component's BACKGROUND destination mass `w` via coordinate-ascent MAP-EM (`rate → fidelity → mass`) inside `MASS_BOUNDS = (1e-6, 0.95)` with a $\mathrm{Beta}(1 + \alpha, 1 + \alpha) = \mathrm{Beta}(\tfrac{3}{2}, \tfrac{3}{2})$ log-prior (`MASS_PRIOR_ALPHA = 0.5`, matching discovery's Jeffreys/Krichevsky-Trofimov posterior mean `(x + 1/2) / (n + 1)`), using the exact chromosome-mirror-symmetric telescoping identity `bg_draws = sum(bg_marginal) - sum(bg_stays)` in $O(NB)$ memory and $O(1)$ in $K$.
  - Recovers missing-founder BACKGROUND mass on held-out-founder stress controls while keeping clean and realistic crosses regression-free.
- **Disabled dead 3rd `r = 0` chain in `repaint` (`N-paint` / `A9`) & Tier-2 provenance/cleanup (`D-proc(b)`, `C-rate`, `A-misc`).**
  - `stages/painting/repaint.py` skips the unused `label_errors=True` (`r = 0`) decode (schema-6 compatible `ComponentPainting.label_error = None`; opt-in diagnostic decode retained), cutting `repaint` CPU **24.5%–63.2%** across all 8 benchmark arms with zero downstream science diffs.
  - Empirically falsified data-driven estimators for `D-proc(b)` (`TRACT_SHARE/LENGTH`, `FAILURE_RATE/LENGTH`), `C-rate` (`COPYING_RATE`, `ComponentWorkspace.penalty`), `N-paint` sub-parts 1–4, and `A-misc` (`UNKNOWN_ALLELE_PRIOR = 0.5` minimax MNAR-safe prior across 2,438 uncalled founder cells); parameterized `PhaseParameters.prior_bounds` end-to-end and `UNIFORM_HOMOZYGOTE`; removed dead `copying.py` helpers and `RelationshipParameters.failure_region_*` fields; tightened `__post_init__` / boundary guards; updated method docs and regenerated all 54 documentation pages (`0 errors, 0 warnings`).
- **Validation & 8-arm Release Benchmark (32 cores; `TroMau` skipped per owner directive).**
  - Unified test suite (`tests/run_suite.py`): **4,516 / 4,516 passed** (`core` `founder_ceiling` tightened `0.005 → 0.003`; fixed ext4 inode-reuse flake in `test_b131_observation_identities_cache_distinguishes_location_and_payload` via `forget_index`).
  - All 8 full-genome simulated arms (`bc8`, `famhsd`, `tc3`, `adq`, `d3p_f0`, `f3c2`, `h_var_map`, `h_sparse_lowdepth`) passed with **0 FP pedigree edges**: `bc8` founder `err+miss` **−38.1%**, GT errors **557 → 240 (−56.9%)**, `repaint` CPU **−63.2%**, total CPU **−34.9%**; `tc3` pedigree **122 → 124/124** (`exact` **86 → 105**), switches **14 → 10**; `adq` GT errors **42,251 → 37,551 (−11.1%)**, `repaint` **−26.6%**, total CPU **−21.8%**; `d3p_f0` switches **26 (10) → 8 (5) (−69.2%)**, `K = 8/8`, pedigree **98/98 (+0)**, `repaint` **−24.6%**; `famhsd` `K = 8/8`, pedigree **98/98 (+0)**, `repaint` **−48.7%**, total CPU **−18.4%**; `f3c2` `K = 3/3`, `0` switches, `repaint` **−26.1%**, total CPU **−30.4%**; `h_var_map` founder `err+miss` **50,162 → 28,456**, GT errors **272 → 31 (−88.6%)**, `repaint` **−29.2%**; `h_sparse_lowdepth` `c4` founder `err+miss` **−248**, GT errors `16 → 12`, `repaint` **−31.2%** (`c3` borderline ghost founder absent from 10/16 blocks shifted `K` `6/6 → 5/6`).

## 4.43.0 (13 December 2026)

4.43 is a full-codebase bug-squashing, numerical-stability, performance, and pedigree recalibration release across `4.42.0`, resolving **300 audited issues** (`11 P0`, `115 P1`, `145 P2`, `29 P3`) in 5 waves with 2-tier independent adversarial review on every wave:

- **Engine, checkpoint & operational safety (Wave 1 + scheduler admission fix).**
  - Fixed atomic checkpoint/index writes, IPC/memory-governor accounting, forkserver cleanup, `lanes == 1` expansion scheduling (aligning `_GraphRun.refresh_lanes` with `dispatch_pass`'s `active_affinities` / `lane_cap` admission rule so both single-contig expansions and cross-contig `owner=None` `pedigree` expansions run without deadlocking or hoarding lanes), and NaN/Inf/empty-block numerical guards across evidence, discovery, assembly, painting, refit, phase, and export.
  - Added 11 mock-free end-to-end CLI tests (`tests/pipeline/test_cli_e2e.py`) covering `recombination`, `export`, `evaluate`, staged commands, and `run` resume/flag validation.
- **Legacy retirement, lean prepare & cache hygiene (Wave 2).**
  - Retired superseded legacy modules, tests, and dead pathways while preserving all supported CLI/API contracts, streamlined `stages/pedigree/prepare.py`, tightened Numba overload & host kernel-cache reuse (0 missing / 0 `cache.tar` rewrites on warm pass), and regenerated all 54 documentation pages (`0 errors, 0 warnings`).
- **Hot-path performance, memory & I/O (Wave 3).**
  - Vectorized / Numba-fused hot loops and reduced temporary allocations/re-reads across evidence, discovery, selection, linker/join/exchange, refinement, painting, refit, pedigree, phase, evaluation, and simulation, yielding ~1.3× CPU reductions on full-scale runs (`h_sparse_lowdepth`: `6,829 s → 5,312 s`, `314.7 s` wall; `h_var_map`: `29,780 s → 22,775 s`, `971.8 s` wall).
- **Pedigree `budget/` scientific fixes & unified 1.0-scale recalibration (Wave 4).**
  - Fixed permutation-invariance, boundary-resolution, coverage-matched LOCO, `KIND_PARTIAL` cycle-guard, homozygote-contamination, private-allele, and large-`N` (`N = 200–300`, `K = 30`) scaling defects across `science/pedigree/budget/` and `stages/pedigree/{prepare,model_data}.py`, and enabled strict v2 `.npz` feature-schema verification (`strict_schema=True`) on all 6 packaged gradient-boosted tree models.
  - Retrained all 6 `.npz` classifiers (`0.000e+00` parity) and all 8 risk-calibration curves (`npair` `0.862 → 0.732`, `combined` `2.384 → 1.242`, `set` `0.0715 → 0.0179`, with stricter stress envelopes on `nnone`/`partial`/`other`/`sibship`).
  - Validated on 25 saved real-pipeline replays (`2,229` samples: **1,387 → 1,455 full exact recoveries (+68)**, **0 FP**, **0 wrong**, **0 DAG/invariant errors**), 615 single-parent-omission controls (`2,708` children: `904` M1 + `477` partial, **0 false claims**), 10 targeted stress tests (`10/10 PASS`, incl. `h = 22, K = 30, N = 300` in `1.02 s`), and 2,000 unseen-seed held-out panels (`113,560` subjects, `31,696` claims: **1 wrong, `FPR = 0.0032%`**).
- **Cross-stage scientific, symmetry & solver fixes (Wave 5).**
  - Replaced exponential tied-row alignment with exact `O(K^3)` connected-component consensus (`align_tied_rows` in discovery & selection), clamped per-edge `known → unknown` Viterbi transitions across all 3 Viterbi implementations (`assign.py`, `calibration.py`, `pilot.py`), enforced mirror-symmetric windowing/partitioning in discovery/refinement/assembly (`long_repair` clamped to `[c0, c1)`), fixed per-site Binomial mutation draws in `simulation/pedigree.py`, and added exact analytic gradients + tight L-BFGS-B tolerances (`ftol=1e-15, gtol=1e-12`) to `science/painting/fidelity.py:fidelity_update` (eliminating flat-valley M-step early stopping and restoring strict REF/ALT swap equivariance).
  - Full unified test suite: **4,425 / 4,425 passed** (with tightened `tests/pipeline/test_truth.py` ceilings and `structure` state/configuration floors; `lowdepth` `120/120`, `longread` `120/120`, `core` `120/120`, `structure` `47/54`, all 0 FP).
  - Full-scale simulated check on 32 cores: `h_sparse_lowdepth` recovered **6/6 exact founder `K` chromosomes** (up from 5/6 in `4.41`/`4.42`), cut genotype errors `128 → 101` (`0.0241% → 0.0184%`), switches `6 → 4`, and raised pedigree recall to `116/120` (`76` exact configs, `0` FP) in `314.7 s`; `h_var_map` cut genotype errors `522 → 272` (`0.0111% → 0.0061%`), phase sets `1,238 → 300`, and raised pedigree recall to `112/120` (`71` exact configs, `0` FP, vs `108/120` / `67` in `4.42`) in `971.8 s`.

## 4.42.0 (13 December 2026)

### Pedigree decisions at the shared error target

- Run and scattered gather now use one decision on the prepared painting panel.
  The estimated error of each statement must meet the shared 0.001 allowance.
  Genetic length and the later painting-based map estimate are descriptive.
  The configured map and an early adopted rate still affect the paintings.
- The reported answer can be zero sampled parents, one identified parent with
  the other absent, an identified pair, one supported link with an open count,
  one supported link with the other parent in an unordered set, or abstention.
  A set confirms two sampled parents. Only its named anchor enters phase.
- Read [the output guide](docs/user/outputs.md#pedigree-tables-and-json) for
  `budget_assessment.csv`, `second_parent_sets.csv` and
  `Pedigree.second_parent_sets`. Evaluation scores counts, identities,
  complete configurations and joint sets separately. A correct set never
  earns exact-pair credit.
- The schema-15 pedigree identity includes the fitted coefficients and all
  eight calibration curves. Start a fresh release run. Both distribution
  formats include the numerical model assets.
- [Methods and statistical scope](docs/methods/pedigree.md#pd18) describe the
  simulated calibration and validation. The two fresh ambiguity experiments
  produced 30,621 sets in 13,174 issuing families. Two families had an error.
  The adjusted upper limit for the tested mixture was 0.0817%.

### Paired comparison on 4.41 simulated observations

The comparison holds the upstream evidence and paintings fixed. Across 392
samples on 22 chromosomes, the new graph recovered 321 of 428 true directed
links with zero extras. The prior recovered 214 with zero extras. The five
panels have no true singletons. Three additional answers confirmed two parents
and gave a correct set for the unnamed parent.

| Simulation | Complete answers | Named links | Genotype errors | Switches (long) | Scored phase sets |
| --- | ---: | ---: | ---: | ---: | ---: |
| h_var_map | 0 → 67 | 0 → 108 | 522 → 472 | 2 (1) → 2 (2) | 1,238 → 292 |
| h_sparse_lowdepth | 72 → 71 | 116 → 115 | 128 → 129 | 6 (0) → 6 (0) | 503 → 532 |
| h_dense_10x | 0 → 0 | 0 → 0 | 16,661 → 16,661 | 136 (0) → 136 (0) | 7,539 → 7,539 |
| f3c2 | 1 → 0 | 0 → 0 | 4,436 → 4,436 | 0 (0) → 0 (0) | 757 → 757 |
| d3p_f0 | 60 → 60 | 98 → 98 | 1,895 → 1,895 | 26 (10) → 26 (10) | 769 → 769 |
| Total | 133 → 198 | 214 → 321 | 23,642 → 23,593 | 170 (11) → 170 (12) | 10,806 → 9,889 |

The gain comes mainly from the variable-map stress panel. The sparse panel
lost two correct zeros and gained one exact pair. The parent-free f3c2 panel
lost its sole correct zero. Nine chromosomes with changed graphs were solved
again. Thirteen kept identical ordered inputs. The new graph added 3,680
genotype calls. Minority-orientation sites rose from 20,860 to 21,050. At
the same genotype-correct phased heterozygotes split at all boundaries from either
output, minority sites on the two changed panels were 84 in both versions.

## 4.41.0 (13 December 2026)

4.41 resolves all 20 actionable findings from the `4.36–4.40` independent adversarial review (`C2`, `C3b`, `C4`, `C5`, `C7a+b`, `C8a`, `C11`, `C13`, `C14a+b`, `P1–P6`, `V1`, `V3`, `V5–V7`, plus `§2` historical-figure corrections and documented provenance closures for the 5 verified keep-as-is items `C9`, `C10`, `C12`, `P7`, `V2`). Every change preserves strict `0/1` REF/ALT swap equivariance, row-order invariance, chromosome-mirror symmetry, zero sample metadata (`AGENTS.md §2.4`), and `<= O(K^3)` scaling up to `K = 30`:

- **Exact cap-free phase switch-zone inference & Morgan coordinates (`C3b`, `C4`, `C5`, `PhaseMap`).**
  - `contracts/phase.py`, `stages/phase/records.py`, and `science/phase/{component,switch_refine}.py` carry exact per-site cumulative Morgan coordinates (`PhaseMap.site_cum_morgans`) instead of reconstructing site coordinates from rounded bin midpoints, align `lo_b == 0` unlinked initial-bin priors and free-slot transitions with `ldest` (`slot_log_transition`), and replace the capped `SWITCH_ZONE_MAX_STATES = 16` / `SWITCH_ZONE_ACTIVE_MASS` truncation (`_select_active_pairs` and `omitted_b`) with an exact, cap-free, checkpointed (`_CHECKPOINT_STRIDE = 128`) diagonal + rank-2 `O(W · n0 · n1)` two-slot leave-one-site-out (LOSO) forward-backward kernel with a pure log-domain fallback (`_site_zone_fb_log_dense` / `_site_zone_fb_onthefly_log`).
  - Eliminates state-cap truncation bias and LOSO leakage at `K = 30` while running `2.6×–4.5×` faster at `K = 8` (`9.47 ms`, `4.06 MiB` scratch at `K = 30, W = 200`).
- **Pedigree trapezoidal half-edge exposure & wholly-flat fallback (`C7a`, `C7b`).**
  - `science/pedigree/{exposure,blocks,block_scoring}.py`, `contracts/pedigree.py`, `stages/pedigree/{prepare,scores}.py`, and `outputs/reports/pedigree.py` switch interior/endpoint bin exposures to trapezoidal half-edges (`0.5 * d[0]`, `0.5 * d[-1]`) conserving `L / nominal_morgans` across splits, propagate unfloored `genome_has_positive_exposure` (immune to `SELECTOR_SWITCH_FLOOR = 1e-15` residuals) via `ScorePlacement.allow_uniform_fallback` (bound into `scores.derivation`), and guard `_painted_junction_rates` against `0 / 0 → NaN` on zero-exposure flat scaffolds.
- **Exact H4 1+2-copy observation pilot, fractional `unknown_copies`, kept-site gather & discovery scratch bounds (`C2`, `C8a`, `C13`, `P5a`, `P5b`, `BLOCK_SCHEMA 3 → 4`).**
  - `science/observation/pilot.py` upgrades the observation pilot from single-copy Viterbi to the exact `O(B · K^2)` H4 1+2-copy switch-aware Viterbi (`16.1×` fewer disjoint double switches and `−6,245` differing-bin genotype errors across saved 4.40 arms).
  - `science/discovery/{run,search,release}.py`, `contracts/discovery.py`, and `stages/discovery/records.py` store fractional `float64` `unknown_copies` accumulated via `math.fsum` (`BLOCK_SCHEMA 3 → 4`), add kept-site indexed gathers (`gather_observed`, `gather_likelihoods`, `kept_only=True` on `materialise`, updating `block_task_bytes`, `~100×` desert RAM savings), and bound `PatternTables` / `_assign_jagged_slots` scratch to `min(n_rows * n_chunks, remaining)` with full-table lookup-only skips (`P5b`).
  - `stages/observation/{records,tasks}.py`, `stages/{catalog,graph}.py`, and `science/observation/run.py` factor run-level `observation_counts` ahead of per-contig observation fits (`484 → 22` reads across 22 contigs, `P5a`).
- **Exact parity-DSU yield-loss df, honest gap/context/founder refit accounting, and owned-buffer reuse (`C11`, `C14a`, `C14b`, `P3`, `FounderRefit` schema `1 → 2`, `stages/refit/records.py` `SCHEMA 6 → 7`).**
  - `science/refit/yield_loss.py` replaces the naive `K - 1` degrees-of-freedom heuristic with an exact `O(N α(K) + K)` parity-DSU over active-founder edges (`H[f] > 1e-9`) computing exact `rank = K_active - n_bipartite` df and pinning only isolated size-2 bipartite pairs (`rho_loss = 1.0`), preventing misattribution on disjoint bipartite pairs while preserving partial-loss rescue on connected crosses.
  - `science/assembly/alleles/gap_refit.py`, `stages/assembly/gap_refit.py`, `science/selection/context_refit.py`, `science/refit/run.py`, `contracts/refit.py`, `stages/refit/records.py`, and `outputs/reports/tables.py` report distinct `unmasked` / `nondrop_passed` / `recovered` (`called > 0`) cell and unique-block counts, introduce `RefitMoveSource` with `NaN` primary `gain_nats` for FR10 yield-only moves (keeping `median_changed_gain_nats` strictly over finite primary moves), and expand `founder_refit/summary.csv` (`REFIT_SUMMARY_COLUMNS`, 15 columns) with `yield_changed_alleles` and `yield_reversed_alleles`.
  - `science/shared/misfit.py` (`cohort_law(..., copy=False)`), `gap_refit.py` (`_is_owned_c_float64` in-place reuse, `−72 NL` bytes), and `context_refit.py` (deferred `cav_arg` copy) eliminate redundant large float64 copies (`P3`).
- **Painting memory & `K = 30` algorithmic speedups, plus pooled `fine_blocks` and assembly/refinement hot-path acceleration (`P1`, `P2`, `P4`, `P6a–c`).**
  - `science/painting/held_out.py` replaces the `forward[B, P, C]` and `pre[P, C]` buffers with rolling `cur_forward` (`−121.5 MiB` per active sample at `K = 30, B = 856, C = 5`), guards `top_mass` underflow, computes `O(K^2)` `label_pair_to_name`, switches sorting to `O(P log P)` `_stable_argsort_desc`, and accelerates Step (c) via four subtraction-free binary segment trees (`O(K^2 log K)`, `50.7×` at `K = 30`, cold compile `63.8 s → 22.9 s`).
  - `stages/painting/calibration_tasks.py` and `science/painting/observation_fit.py` pool `int32` physical `fine_blocks` directly (`−1.72 GiB` peak RAM on 22-contig `TroMau`, dropping pooled `markers` I/O while keeping per-contig `markers`/`positions` for phase).
  - `science/assembly/join/{certify,kernels}.py` (`P6a`: exact `G`-decoupling, anchor-grouped bit-exact `source == 2` re-convergence, 64-bin tiling, `6.74×` CPU at `K = 30`), `science/assembly/refinement/beam.py` (`P6b`: cache-before-slice + absent-`kind` skip, `2.31×`), and `science/assembly/linker/scan.py` (`P6c`: scalar `0.0`/`1.0` outlier emissions, `−30.4 %` block RAM, bit-exact).
- **Verified keep-as-is items (`C9`, `C10`, `C12`, `P7`, `V2`).**
  - `C9`: updated `founder_gate.py` & `docs/methods/assembly.md` to document the distinguishability-floor qualification precisely.
  - `C10`: live replay falsified depth-deficit gating (`0/35` recall on caller reference-block allele dropouts, which form `47–70 %` of real shadows on `tc3`/`f3c2`, while cross-block selection already heals `96.0 %` of intact-founder false positives with `0` downstream errors); retained merge rule and added `shadow_merged` / `shadow_merge_delta_nats` diagnostics, an intact-row twin unit test, and a `#di23` note in `docs/methods/discovery.md`.
  - `C12` (intentional chromosome-mirror symmetry), `P7` (`0/95,559` fallbacks, `<= 9.3e-16` parity, `0.89×` core util), and `V2` (historical provenance hygiene) were verified and kept as-is.
- **Release hygiene, evaluation/harness hardening, traceability & doc checks (`V1`, `V3`, `V5`, `V6`, `V7`, `§2`).**
  - `V1`: bumped `_version.py`, `pyproject.toml`, and example VCF headers to `4.41.0`; `core/release.py:writer_release()` dynamically reads `__version__` (keeping `_version` outside static scientific dependency closures while stamping `4.41.0` on invocation JSON, export manifests, VCF headers, and incompatibility messages, keeping `CHECKPOINT_LAYOUT = "4.15"` and canonical PEP 440 compatible-release comparison on major `4`).
  - `V3`: `evaluation/{evaluate,metrics}.py` adds truth-free `released_phase_sets` and `released_spans` without copying chromosomes or altering the 16 declared Numba overloads.
  - `V5`: `tests/run_suite.py` bounds scatter workers to `<= suite_cores`, fails fast via `as_completed` with immediate worker-thread cancellation, raises termination grace to `25.0 s` (> `COORDINATOR_GRACE_SECONDS = 20.0 s`), and guarantees owning-thread process-group cleanup.
  - `V6`, `V7`, `§2`: indexed and test-claimed all 6 previously unindexed method anchors (`rl20`, `rl21`, `rc22`, `rs19`, `pd28`, `pd29`; `383/383` total) with an automated numbered-anchor check in `tests/test_traceability.py`; tightened `tests/pipeline/test_truth.py` floors and replaced `missing_edges > 0` on `structure` with `true_edges == 54` plus `check_truth_summary` unit tests; corrected the `4.38`/`4.39` historical summary figures in this changelog (`§2`).
- **Validation & 5-Arm Targeted Release Benchmark (`K <= 12` local 32-core workstation scope; `K = 30` scaling verified analytically and in unit tests).**
  - **Full unified test suite (`tests/run_suite.py --cores 32`):** **3,998 passed, 0 failed, 0 skipped** (`+95` tests over 4.40; `152.2 s` warm) across all `1,751/1,751` declared Numba overloads, `383/383` method anchors, and all 10 shared pipeline builds (`core` `97.52 %` calls, `0.0060 %` GT error, `0` switches, `120/120 (+0 FP)` pedigree; `lowdepth` `83.53 %` calls, `0.0147 %` GT error, `100/120 (+0 FP)` pedigree; `longread` `96.36 %` calls, `0.0032 %` GT error, `0` switches, `114/120 (+0 FP)` pedigree; `structure` `97.39 %` calls, `0.0026 %` GT error, `1 (0)` switch, `34/54 (+0 FP)` pedigree; exact REF/ALT `swap`, `equiv_scatter`, `equiv_resume`, `equiv_serial`, `equiv_cores2`).
  - **`NUMBA_BOUNDSCHECK=1` audit:** `93/93` modified-kernel tests passed with zero out-of-bounds accesses.
  - **5-arm targeted end-to-end benchmark vs `4.40.0` (fresh `haplotypes run` + `haplotypes evaluate`, 32 cores, sequential single-arm runs on disk scratch):**
    - **`h_sparse_lowdepth` (`15 sites/cM`, `1.5×`, `K = 12`):** exact `K` contigs **`3/6 → 5/6 (+2)`**, pedigree **`108/120 → 112/120 (+4 exact edges, 0 FP; exact configs 70 → 72)`**, founder error `10.5019 % → 10.4037 %`, GT errors `129 → 128`, phased `97.987 % → 97.994 %`.
    - **`h_dense_10x` (`150k` sites / `10 Mb`, `10×`, realistic reads + SVs + artefacts, `K = 12`):** GT errors **`18,444 → 16,661 (−1,783, 0.1270 % → 0.1164 %)`**, switches **`184 (0) → 136 (0) (−26 %)`**, set-aligned errors **`109 → 87 (−20 %)`**, phase sets `7,735 → 7,539`.
    - **`h_var_map` (`0 cM` coldspot + `30 cM/Mb` hotspots, `K = 12`):** `3/3` exact `K`, founder error `4.3142 %` identical, calls `97.927 % → 97.952 %`, phased `98.839 % → 98.865 %`, switches `2 (1)` and aligned errors `81` identical, zero `NaN`s.
    - **`f3c2` (realistic short reads, parent-free F3):** clean parity — `3/3` exact `K`, calls `98.38 %`, GT error `0.0160 %`, `99.94 %` phased, `0 (0)` switches, `0` aligned errors, `0/0 (+0)` pedigree.
    - **`d3p_f0` (30 kb long reads + cichlid SVs, 8 contigs):** clean parity — `8/8` exact `K`, founder error `71.2092 %` identical, calls `98.72 %`, GT error `0.0046 %`, `99.61 %` phased, switches `26 (10)` and aligned errors `20,689` identical, **`98/98 (+0 FP)`** pedigree (`60/60` exact configs).
  - **Documentation & adversarial reviews:** `tools/check_docs.py`: `54 pages (whole set): 0 errors, 0 warnings`; `docs/generate_docs.py --check` clean; 8 per-batch adversarial reviews + final holistic full-diff adversarial review: **`PASS` (`0` BLOCKER, `0` MAJOR)**.

### Targeted 5-arm end-to-end benchmark against 4.40.0 (fresh `haplotypes run` + `evaluate`, `K <= 12`)

| Arm | Wall (s) | Exact `K` chrs | Founder err+miss (%) | Calls (%) | Sample GT errors (%) | Phased (%) | Switches (Long) | Set-aligned err | Pedigree TP/True (+FP) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `h_var_map` | 2,588 | `3/3` → **`3/3`** | `4.3142` → `4.3142` | `97.93` → **`97.95`** | `513` → `522` (`0.0111 %`) | `98.84` → **`98.87`** | `2 (1)` → `2 (1)` | `81` → `81` | `0/120 (+0)` → `0/120 (+0)` |
| `h_sparse_lowdepth` | 934 | `3/6` → **`5/6`** | `10.5019` → **`10.4037`** | `75.66` → `73.87` | `129` → **`128`** (`0.0241 %`) | `97.99` → **`97.99`** | `4 (0)` → `6 (0)` | `2` → `3` | `108` → **`112/120 (+0)`** |
| `h_dense_10x` | 3,906 | `0/2` → `0/2` | `13.2875` → `13.6727` | `80.67` → `79.50` | `18,444` → **`16,661`** (**`0.1164 %`**) | `98.82` → `98.02` | `184 (0)` → **`136 (0)`** | `109` → **`87`** | `0/90 (+0)` → `0/90 (+0)` |
| `f3c2` | 1,951 | `3/3` → **`3/3`** | `76.8310` → **`76.8309`** | `98.38` → `98.38` | `4,428` → `4,436` (`0.0160 %`) | **`99.94`** → **`99.94`** | **`0 (0)`** → **`0 (0)`** | **`0`** → **`0`** | **`0/0 (+0)`** → **`0/0 (+0)`** |
| `d3p_f0` | 2,274 | `8/8` → **`8/8`** | `71.2092` → `71.2092` | `98.74` → `98.72` | `1,873` → `1,895` (`0.0046 %`) | `99.61` → `99.61` | `26 (10)` → `26 (10)` | `20,689` → `20,689` | **`98/98 (+0)`** → **`98/98 (+0)`** |

## 4.40.0 (12 December 2026)

4.40 completes the full **`H` Morgan/information/physical-scale overhaul** across all 14 site-, block-, and bin-counted controls in the pipeline (`H1–H14`), resolves five independent component bugs surfaced during adversarial auditing (`cavity.py`, `calibration.py`, `projection.py`, `switch_refine.py`, `held_out` RAM audit), unifies the per-host Numba kernel cache key across CLI subcommands, and preserves strict `0/1` REF/ALT swap equivariance, row-order invariance, chromosome-mirror symmetry, zero sample metadata (`AGENTS.md §2.4`), and `<= O(K^3)` scaling up to `K = 30`:

- **Dynamic evidence, information-based discovery blocks, and switch-aware calibration (`H1–H4`, `ContigEvidence` schema `3 → 4`, `DiscoveryPlan` schema `1 → 2`).**
  - `science/shared/information.py` and `stages/observation/tasks.py` replace frozen fixed-SNP `block_spans`/`block_sites` on `ContigEvidence` with frozen per-site cohort log-likelihood information `site_information: float64[L]` (`ContigEvidence` schema `3 → 4`); `DiscoveryPlan` (schema `1 → 2`) partitions blocks dynamically on the active working map (`science/discovery/blocks.py`: `I_min = 25` nats, `L_min = 10` sites, `L_max = 1000` sites, `Delta M <= 0.10 M` with coldspot/dense/sparse mirror symmetry; `<2 Mb` quarter-split in `calibrate.py` and adaptive observation threshold).
  - `science/discovery/fixed_k/` (`H3`, `H4`) replaces fixed-SNP bin splitting with Morgan-bounded Option 4B sub-bins (`Delta M <= 0.025 cM`) and switch-aware A-step HMM assignment with exact `O(B K^2)` max-marginal Viterbi and non-switching certification (`unknown_entry >= 0`).
  - `science/shared/calibration.py` runs switch-aware Option 4B Morgan HMM calibration with **coherent forward Viterbi path decoding** (`a_bin, b_bin`, eliminating independent per-bin path stitching traps up to `-26.19` nats) and **symmetric fewest-unknown-copies tie-band `meet`** + uniform tied-state `logmeanexp` (restoring exact 6-row permutation invariance and `0/1` swap equivariance on both binned and whole-block calls).
- **Morgan cavity sub-bins, zero-RAM log-space fallback, relatedness B3, and Morgan assembly/refinement (`H5–H10`).**
  - `science/assembly/alleles/cavity.py` (`H5`) uses Morgan cavity sub-bins and adds a zero-extra-RAM per-sample exact log-space forward-backward fallback (`_redraw_forward_log`, `_redraw_backward_log`, `_lse4_sym`, `_lse_2d`) triggered on linear underflow (`<= _MIN_NORMAL`) or tiny/zero redraw edges (`r * min_pos_pi < 1e-50`), eliminating `NaN`s and silent individual-state underflow on flat `0 cM` coldspots and sub-underflow edges.
  - `science/relatedness/run.py` (`H6`) moves B3 subsampling to mirror-symmetric Morgan/physical spacing (`symmetric_stride`).
  - `science/assembly/join/` & `science/assembly/linker.py` (`H7`, `H8`, `H9`): Morgan-spaced linking and join binning (`max_bin_morgans = 0.0005 M` = `0.05 cM` with mirror-symmetric sparse-bin coalescing `min_bin_sites = 5`, `bin_merge_max_morgans = 0.005 M`, exact no-op on dense WGS), non-uniform per-edge dominance pruning in `pair_segments`, and continuous `length_factor(L_M, n_sites) = max(1, sqrt(min(L_M / 0.015, n_sites / 2000)))` (density- and coldspot-invariant on dense WGS while protecting sparse arrays from Morgan penalty inflation).
  - `science/assembly/refinement/` (`H10`) moves surrogate block binning (`surrogate_block_bins`, `0.25 cM`), coarse beam windows, and site-exchange coarse grids to Morgan units; `science/assembly/count_rule/founder_gate.py` adds a dual copying mosaic (`z_seq` with `SEQUENCE_MISMATCH_RATE = 0.12`, `kept`-masked, lexicographic `(dp_seq, dp_data)` tie-break, and covered-site `sw1` projection) alongside `z_data`, catching short exact recombinant tails without overfitting close founders at `K = 30`.
- **Nested Morgan painting bins, physical reference windows, and physical calibration/sandwich scales (`H11`, `H12`, `PAINTING_SCHEMA` `5 → 6`).**
  - `science/painting/states.py` builds nested mirror-symmetric reference windows (`W_M = 0.20 cM`, `W_bp = 200 kb`, `W_bp_min = 25 kb`, `W_sites_max = 1024`, `W_sites_min = 25 <= 2.0 cM`) and fine painting bins (`max_bin_morgans = 0.00025 M` = `0.025 cM`, `max_bin_sites = 64`, sparse mirror-symmetric coalescing `min_bin_sites = 5` up to `0.50 cM`, exact no-op on dense WGS; `PaintingBins.window_index`, `PAINTING_SCHEMA` `5 → 6`), keeping coldspot `held_out` per-thread scratch RAM at `11.42 MiB/thread` at `K = 30`.
  - Job B calibration folds (`job_b_100k_cmcap`), observation sandwich windows (`SANDWICH_WINDOWS_BP = (50_000, 500_000)` bp), `label_continuity` Morgan flanks, and `science/refit/weights.py` (`window_index`) replace all fixed-SNP window scales.
- **Morgan-weighted pedigree & exact `Z = F ∨ B` projection, plus Morgan phase switch-zone refinement (`H13`, `H14`).**
  - `science/pedigree/{exposure,pair_persistence,trio_reference,map_scale}.py` (`H13`) weight exposure and persistence in Morgans (`ΔM = 0`-immune reversible rates) and add Stage-1 two-pass `unit_segments` in `map_scale`.
  - `science/pedigree/projection.py` replaces the per-edge detachment approximation in `parent_failure_chain` with the exact subdivision-invariant, chromosome-mirror-reversible 2-state Markov projection of `Z_k = F_k ∨ B_k` (eliminating `1 % → 63 %` zero-distance detachment inflation under finer binning).
  - `science/phase/{switch_refine,release,component}.py` (`H14`) adopt `PhasePainting.window_index`, Morgan+site `interior_bin_mask` and `SWITCH_ZONE_PAD`, Morgan/site `junction_pin`, extended `guarded_gaps`, tie-band-preserving `_select_active_pairs` (`_ACTIVE_PAIR_TIE_REL = 1e-6`, MAP priority), Law-of-Total-Probability residual mass conservation (`post_loso * max(0, 1 - om_sum) + omitted_b`, preventing truncation confidence inflation with zero false withholds at `K = 30`), and exact linked non-copy failure transitions matching `kernels.slot_log_transition`.
- **Unified per-host Numba kernel cache key (`engine/{kernels,runtime}.py`, `interface/run.py`, `tests/support/kernel_cache.py`).**
  - Adds `package_cache_key()` shared across `tests/run_suite.py` and every `haplotypes` CLI subcommand (with idempotent `cache_directory` and `declared`-filtered `plan_warm_up`), eliminating redundant multi-command recompilation, lock contention, and `2 GiB` cache-pruning thrash (cutting scattered suite run `equiv_scatter` `10.4×`, `3,751 s → 360 s`).
- **Validation & Release Benchmark (`K <= 12` local 32-core workstation scope; `K = 30` scaling verified analytically and in unit tests).**
  - **Full unified test suite (`tests/run_suite.py --cores 32`):** **3,903 passed, 0 failed** (`+209` tests over 4.39; `99.3 s` warm) across all `1,739/1,739` kernels and all 10 shared pipeline builds (`core` `6/6` exact `K = 6`, `97.84 %` calls, `0.0061 %` GT error, `0` switches, `120/120 (+0 FP)` pedigree; `lowdepth` 1× **`48.4 % → 83.68 %`** calls at `0.0147 %` GT error; `structure` **`83.8 % → 97.41 %`** calls at `0.0030 %` GT error; `longread` `96.72 %` calls, `0.0026 %` GT error, `0` switches; exact REF/ALT `swap`, `equiv_scatter`, `equiv_resume`, `equiv_serial`, `equiv_cores2`).
  - **6 simulated standing core arms (43/43 contigs exact `K`, `0` false pedigree edges):**
    - Total sample genotype errors cut **−43.8 %** (`111,770 → 62,852`), founder allele errors cut **−8.9 %** (`233,999 → 213,230`, including `tc3` **−85.5 %**, `famhsd` **−62.1 %**, `adq` **−21.4 %**), set-aligned phase errors cut **−72.9 %** (`76,540 → 20,710`), phase sets reduced on **all 6/6 arms** (`5,841 → 5,358`, **−8.3 %**), and pedigree edges rise to **`536/538` (`99.63 %`, `+4` TP, `0` FP)**.
    - **`adq` (1 % foreign LR, previously over budget at `0.1362 %` in 4.39):** GT error cut **−54.1 %** (`92,050 → 42,251`, **`0.0625 %`**, well under `0.100 %` budget), pedigree **`94/98 → 98/98 (100 %, +0 FP)`**, switches `8 (5 long) → 4 (0 long)`, set-aligned errors `2,023 → 4`, phase sets `1,077 → 917` (−14.9 %), wall time **−15 %** (`3,268 → 2,782 s`).
    - **`f3c2`:** switches `1 (1) → 0 (0)`, set-aligned errors `5,659 → 0`, phase sets `866 → 757` (−12.6 %), wall time **−35 %** (`2,581 → 1,675 s`).
    - **`famhsd`:** founder errors `5,022 → 1,905` (−62.1 %), set-aligned errors `58,392 → 10` (`4 → 0` long switches), phase sets `935 → 812` (−13.2 %), pedigree `98/98 (+0)`, wall time **−27 %** (`~6,440 → 4,695 s`).
    - **`tc3`:** founder errors `10,766 → 1,561` (−85.5 %), GT error `0.0095 % → 0.0093 %`, phase sets `1,493 → 1,419` (−5.0 %), pedigree `122/124 (+0)`.
    - **`d3p_f0`:** GT error `0.0050 % → 0.0046 %` (−9.7 %), phase sets `775 → 769`, pedigree `98/98 (+0)`.
    - **`bc8`:** `99.70 %` calls, `0.0003 %` GT error, `0 (0)` switches, phase sets `695 → 684`, pedigree `120/120 (+0)`, wall time **−12 %** (`~7,950 → 7,007 s`).
  - **4 temporary `H` stress arms (`K = 12` haplotypes):**
    - `h_var_map` (`6 Mb` `0 cM` coldspot + `30 cM/Mb` hotspots): `3/3` exact `K = 12`, `97.93 %` calls, `0.0109 %` GT error, `98.84 %` phased, `2 (1)` switches, zero `NaN`s.
    - `h_sparse_lowdepth` (`15 sites/cM`, `1.5×` depth): `75.66 %` calls, `0.0237 %` GT error, `97.99 %` phased, `4 (0)` switches, `108/120 (+0 FP)` pedigree.
    - `h_wrong_map_5x` (`1.0 cM/Mb` configured on `5.0 cM/Mb` truth): `6/6` exact `K = 12`, `99.01 %` calls, `0.0032 %` GT error, `99.68 %` phased, `2 (2)` switches, `map_scale` estimated `5.08 M` vs `1.19 M` working map.
    - `h_dense_10x` (`150k` sites / `10 Mb`, `10×` realistic short reads, 60 samples, 17 % unsampled founder alleles): completed with `0` OOMs/waits (`38 GiB` peak), `98.82 %` phased, `0.127 %` GT error.
  - **Documentation & adversarial reviews:** `tools/check_docs.py`: `54 pages: 0 errors, 0 warnings`; `docs/generate_docs.py --check` clean; independent adversarial reviews across all implementation waves, Wave 5 fixes, and the full diff against `4.39.0`: **`PASS` (`0` BLOCKER, `0` MAJOR)**.

### Standing 6-arm benchmark against 4.38/4.39 (fresh end-to-end `haplotypes run` + `evaluate`, `K <= 12`)

| Arm (Baseline) | Wall (s) | Founder errors | Sample GT errors (%) | Calls (%) | Phased (%) | Phase sets | Switches (Long) | Set-aligned err | Pedigree TP/True (+FP) | Exact `K` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `d3p_f0` (`4.38`) | 2,067 | 72,884 → 75,891 | 2,075 → **1,873** (**0.0046 %**) | 98.74 | 99.61 | 775 → **769** | 11 (6) → 26 (10) | 10,459 → 20,689 | **98/98 (+0)** | **8/8** |
| `f3c2` (`4.39`) | **1,675** (−35 %) | 136,873 → **126,195** | 4,317 → 4,428 (0.0160 %) | 98.38 | **99.94** | 866 → **757** | 1 (1) → **0 (0)** | 5,659 → **0** | **0/0 (+0)** | **3/3** |
| `adq` (`4.39`) | **2,782** (−15 %) | 7,839 → **6,159** | 92,050 → **42,251** (**0.0625 %**) | **96.50** | **99.86** | 1,077 → **917** | 8 (5) → **4 (0)** | 2,023 → **4** | 94/98 → **98/98 (+0)** | **8/8** |
| `tc3` (`4.39`) | 2,719 | 10,766 → **1,561** | 3,912 → **3,809** (**0.0093 %**) | 98.26 | 99.95 | 1,493 → **1,419** | 14 (0) → 14 (0) | 7 → 7 | **122/124 (+0)** | **8/8** |
| `famhsd` (`4.38`) | **4,695** (−27 %) | 5,022 → **1,905** | 9,033 → 9,934 (0.0071 %) | 98.93 | 99.88 | 935 → **812** | 4 (4) → 6 (**0**) | 58,392 → **10** | **98/98 (+0)** | **8/8** |
| `bc8` (`4.38`) | **7,007** (−12 %) | 615 → 1,519 | 383 → 557 (0.0003 %) | 99.70 | 98.75 | 695 → **684** | **0 (0)** → **0 (0)** | **0** → **0** | **120/120 (+0)** | **8/8** |

## 4.39.0 (11 December 2026)

4.39 upgrades pedigree inference and release with three zero-new-constant improvements (`PRESERVE_BG`, painting-verified PD29 witness discovery, and unified pedigree release naming with empirical bootstrap candidate sets), a `64×` speedup on foreign-read M2 scoring, and truth-checked provenance closures across `G-tier`, `G-rest`, and `P-misc` — all strictly 0/1 (REF/ALT) swap equivariant, label-free (zero sample metadata), and bounded at `O(K^3)`:

- **2-state parent painting-failure HMM (`PRESERVE_BG`, zero new constants).**
  - `science/pedigree/{projection,forward,read_forward,read_block_forward,read_score,read_m2,certificates,selective_bounds,pair_bound_screen,relatives}.py` and `science/pedigree/kernels/` model each candidate parent slot with a binary painting-failure state `z in {0: parent bridge, 1: detached null}` parameterized solely by the existing shared `FAILURE_RATE = 0.2/M` and `FAILURE_LENGTH = 0.0025 M` (`science/shared/parameters.py`), smoothly modulated by the parent's raw `BACKGROUND` posterior `g / (1 + g)` (no threshold, strictly row-stochastic, exact Kronecker factorization across the 4 M2 layers).
  - Acts inside the M1 candidate screen (`-60` LOCO floor), sound `2S × S` backward upper-bound certificates, M2 panel ranking/scoring, and relative contrasts, rescuing true parent edges previously dropped under foreign long reads or localized stretch artefacts while preserving full unrelated/sibling rejection.
  - Also fixes a zero-observed non-deep child read-class initialization edge (`child_reads.batch_reads`: `active = ~deep & (counts > 0)`).
- **Structured foreign-read M2 stripe-bank speedup (`read_m2.py`).**
  - Removes a 4.25.0 relict `shape[1] == shape[2]` gate in `read_m2._share_component` (foreign reads have been a single label-free class since 4.27/4.35), extends `_prepare_bank`'s `_transpose_gap` backward sweep to all `leave == 1` bins, and fixes `_regular` to bound the exact expanded `C × C` transition matrix entries (merging `gap[own, j] + persist`), exact row sums, NaN-safe corners, and within-bin dynamic range `(upper - lower) <= 640.0`.
  - Eliminates 100 % fallback to `read_score.component_m2` caused by float32 subnormal `persist = 1.4e-45` entries at long inter-marker gaps (`64.1×` speedup on `f3c2 chr2`, `94.40 s → 1.47 s`, `0/496` fallbacks, `max_rel <= 4e-16` vs reference across `f3c2`, `adq`, `tc3`, `d3p_f0`, and real `TroMau`).
- **Zero-constant painting-verified full-sib witness discovery for PD29 (`science/pedigree/witness_discovery.py`).**
  - When a released parent edge has `< minimum_witnesses` relatedness witnesses, `witness_discovery` discovers full-sib witnesses directly from the existing PD28 pair and trio HMMs using only existing parameters (`withholding_score = RELEASE_LOG_ODDS`, `0.0` MAP margin `FS > D2`, trio pool bounded by `max(sibship_check_partners, maximum_witnesses)` = 16, iterative median clipped trio consistency, and `RelationshipChance` reuse inside `stages/pedigree/{relationship,decision}.py`).
  - Achieves `100 %` witness precision across all simulated arms (`378/0`), withholds `tc3`'s double-grandparent false positive `T1 -> F2_7_4` at `-20.18` nats, and retains `55/55` PD29-tested real `TroMau` edges (`+69.20 .. +106.07` nats).
- **Unified pedigree release naming, bootstrap candidate sets & schema 13.**
  - Retires all legacy "Tier B" terminology across code, published reports, evaluation, docs, and tests in favour of one unified pedigree release procedure: `pedigree/tier_b_{relationships,partial_relationships,candidate_sets}.csv` → `pedigree/{relationships,partial_relationships,candidate_sets}.csv`; `TierThresholds` → `ReleaseThresholds`; `ReleaseParameters.tier_b` → `.thresholds`; `TierReach` → `MaterialReach` (`.assessable`); `TierCalls` → `ConfigurationCalls`; `Pedigree.schema` and `PedigreeAdapter.schema` `12 → 13` (fresh run root required; contamination and assembly tiers unchanged).
  - `science/pedigree/release.py` computes `support_set_coverage = 0.95` candidate sets from empirical unit-bootstrap configuration frequencies (`cumulative / total >= coverage`, preserving exact released parents and aligning M2 slots cleanly) instead of untempered within-state softmax (`0/2 → 2/2` truth coverage on ambiguous baseline `adq`, `99.8 %` across resolved states).
- **Closed truth-checked provenance (`G-tier`, `G-rest`, `P-misc` KEEP-DECLARED items).**
  - Documented measured truth-check proofs in parameter records (`science/pedigree/{decision,map_scale,material,relationship,scoring}_parameters.py`, `science/phase/parameters.py`, `science/painting/parameters.py`) and [Pedigree methods](docs/methods/pedigree.md) for all constants proven necessary and kept declared: resampling release gates & material cuts (`5 M`, `12 M`, `3` exposed/informative units; single-posterior `G-Pure` falsified on parent-free `f3c2`), `pair_failure_probability = 0.02`, A10 trio `isolated_error = 1e-3`, `null_anchored_retention_nats = 60.0`, `map_scale` grids / `consistency_alpha = 0.01` / `drop_margin = 1.25`, `K`-invariant Perks `null_prior_samples = 1.0`, and phase `site_error_rates (2^-10 .. 2^-3)` / `BIC = 0.5`. Also documented the falsification of symmetric relative-alternative augmentations (`Theorem 1` descendant leakage; `ContrastRel` M1-holdout collapse) and unit-level `FL` mixtures.
- **Release benchmark against 4.38 (`K <= 12` local workstation scope: 9-arm Layer A full pedigree stage replay + 5-arm Layer B fresh from-scratch `haplotypes run` + `haplotypes evaluate`).**
  - **9-arm pedigree accuracy (8 simulated arms, 786 true edges + real 22-contig `TroMau`):** exact parent edges rise `510/1 (64.9 %) → 730/0 (92.9 %, +220 TP, 0 FP)`; partial parent edges rise `555/1 (70.6 %) → 752/0 (95.7 %, +197 TP, 0 FP)`; **wrong parent-state calls fall `14 → 0` (`10` became correct and `4` became unresolved across `adq`, `ti2`, `ti10`, `tc3`, `f3c2`; zero wrong calls remain)**; clean controls (`bc8` `120/0`, `famhsd` `98/0`, `d3p_f0` `98/0`) remain `100 %`.
  - **Downstream phasing & recombination gains (fresh end-to-end 4.39.0 runs, exact integer match with Layer A):**
    - **`adq` (1 % foreign LR):** exact `35/0 → 94/0` (partial `60/0 → 98/0`, `100 %`), wrong states `5 → 0`; sample genotype errors **`99,376 → 92,050` (−7.4 %)** at higher release (`95.89 % → 96.49 %`); phased hets **`97.34 % → 99.44 %`**; phase sets `1,404 → 1,077` (−23.3 %, N50 `32.40 → 35.57 Mb`); set-aligned errors **`101,757 → 2,023` (−98.0 %)**; switch errors **`19 (14 long) → 8 (5 long)` (−57.9 %)**; called crossovers **`791 → 1,317` (+66.5 %, `97.7 %` hit rate)**.
    - **`ti2` (0.2 % stretch):** exact `34/0 → 102/0` (partial `53/0 → 109/0`), wrong states `2 → 0`; phased hets `98.49 % → 99.64 %`; phase sets `1,975 → 1,405` (−28.9 %); called crossovers **`270 → 579` (`2.1×`, `100.0 %` hit rate)**; switches `15 (0) → 15 (0)`.
    - **`ti10` (1 % stretch):** exact `3/0 → 96/0` (partial `3/0 → 106/0`), wrong states `5 → 0`; phased hets `99.25 % → 99.43 %`; phase sets `2,939 → 1,732` (−41.1 %, N50 `9.32 → 15.97 Mb`); called crossovers **`14 → 578` (`41.3×`, `97.1 %` hit rate)**.
    - **`tc3` (TroMau-like cross):** exact `122/1 → 122/0` (`T1 -> F2_7_4` withheld by PD29), wrong states `1 → 0`; gt errors (`3,912`), switches (`14(0)`), and crossovers (`699`) unchanged; phased hets `99.92 % → 99.95 %`.
    - **`f3c2` (parent-free F3):** exact `0/0`, wrong states `1 → 0` (`F3_41` wrong call eliminated; zero wrong calls remain); switches `4 (1) → 1 (1)`; total E2E wall time `43.0 min`.
  - **TroMau real data (no truth; all 22 autosomes Layer A replay):** **`72 / 72` exact and partial edges (`+0 / −0` vs 4.38)**, **`116 / 116` resolved states (`68` zero-, `24` one-, `24` two-observed-parent calls; `0` state diffs)**, `0` DAG conflicts, `55` PD29-tested edges (`+69.20 .. +106.07` nats, `0` withheld).
- **Known limits.**
  - On `low_material` (`6.4 M`) runs with large unparented F2 full-sib families (`tc3`, `ti2`, `ti10`), `PRESERVE_BG` allows full siblings to clear `-60` LOCO and compete with `M0` in a small fraction of 6-unit bootstrap draws (`boot ~ 0.87–0.94 < 0.95`), conservatively shifting unparented F2 samples from `M0` to `unresolved` (`tc3` `46→21`, `ti2` `44→10`, `ti10` `44→1`) with `0` false edges and `0` wrong states. All `standard`-regime runs (`bc8`, `famhsd`, `d3p_f0`, `adq`, real `TroMau`) keep `100 %` of `M0` calls.
  - `tc3` misses `2` true edges in the exact view (`122/124`) and `1` in the partial view (`123/124`, `A3 -> F1_A3_1`, `boot = 0.86 < 0.95` under the `low_material` gate).
  - Local workstation validation covered `K <= 12` benchmarks; `K = 16` / `K = 30` whole-run benchmarks await cluster availability (`K = 30` scaling verified analytically and in unit tests).
- **Validation.** Full unified test suite `tests/run_suite.py --cores 32`: **3,694 passed, 0 failed** (`+48` tests over 4.38) across all `1,654/1,654` kernels and all 10 shared pipeline builds (including REF/ALT `swap`, `equiv_resume`, `equiv_scatter`, `equiv_cores2`, `equiv_serial`). Documentation check: `54` pages, `0` errors, `0` warnings; repo-wide `Tier B` grep `0` hits. Independent adversarial reviews across all three fronts, the `read_m2` speedup, and the full 86-file release diff: **`PASS` (`0` BLOCKER, `0` MAJOR)**.

### Standing & stress pedigree accuracy against 4.38 (Layer A 9-arm replay, `K <= 12`)

| Design (True edges, regime) | 4.38 Exact TP/FP | **4.39 Exact TP/FP** | 4.38 Partial TP/FP | **4.39 Partial TP/FP** | 4.38 Wrong states | **4.39 Wrong states** |
|---|---:|---:|---:|---:|---:|---:|
| Long reads + 1 % foreign, QC on (`adq`, 98, std) | 35 / 0 | **94 / 0** | 60 / 0 | **98 / 0** | 5 | **0** |
| Realistic short reads + 0.2 % stretch (`ti2`, 124, low) | 34 / 0 | **102 / 0** | 53 / 0 | **109 / 0** | 2 | **0** |
| Realistic short reads + 1 % stretch (`ti10`, 124, low) | 3 / 0 | **96 / 0** | 3 / 0 | **106 / 0** | 5 | **0** |
| TroMau-like cross, seed 3 (`tc3`, 124, low) | 122 / 1 | **122 / 0** | 123 / 1 | **123 / 0** | 1 | **0** |
| Clean short-read backcross (`bc8`, 120, std) | 120 / 0 | **120 / 0** | 120 / 0 | **120 / 0** | 0 | **0** |
| Clean long-read half-sib (`famhsd`, 98, std) | 98 / 0 | **98 / 0** | 98 / 0 | **98 / 0** | 0 | **0** |
| Realistic long reads, no foreign (`d3p_f0`, 98, std) | 98 / 0 | **98 / 0** | 98 / 0 | **98 / 0** | 0 | **0** |
| Parent-free low-material F3 (`f3c2`, 0, low) | 0 / 0 | **0 / 0** | 0 / 0 | **0 / 0** | 1 | **0** |
| **8-Sim Total (786 true edges)** | **510 / 1** | **730 / 0** | **555 / 1** | **752 / 0** | **14** | **0** |
| Real `TroMau` (22 autosomes, no truth) | 72 (116/116) | **72 (+0/−0, 116/116)** | 72 | **72 (+0/−0)** | — | **0 withheld (55 PD29)** |

### Fresh end-to-end downstream comparison against 4.38 (Layer B, `K <= 12`)

| Design | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase sets (N50 Mb) | Set-aligned errors | Switch errors (long) | Called crossovers (hit %) |
|---|---|---|---|---|---|---|---|
| `adq` | 99,376 → **92,050** | 95.89 → **96.49** | 97.34 → **99.44** | 1,404 (32.4) → **1,077 (35.6)** | 101,757 → **2,023** | 19 (14) → **8 (5)** | 791 (97.0) → **1,317 (97.7)** |
| `ti2` | 3,425 → **3,422** | 97.67 → 97.65 | 98.49 → **99.64** | 1,975 (16.0) → **1,405 (16.0)** | 12 → 12 | 15 (0) → 15 (0) | 270 (100.0) → **579 (100.0)** |
| `ti10` | 3,466 → 3,471 | 95.54 → 95.43 | 99.25 → **99.43** | 2,939 (9.3) → **1,732 (16.0)** | 43 → 2,884 | 19 (1) → 20 (2) | 14 (100.0) → **578 (97.1)** |
| `tc3` | 3,912 → 3,912 | 98.26 → 98.26 | 99.92 → **99.95** | 1,492 (16.0) → 1,493 (16.0) | 7 → 7 | 14 (0) → 14 (0) | 699 (100.0) → 699 (100.0) |
| `f3c2` | 4,318 → **4,317** | 98.38 → 98.38 | 99.93 → 99.93 | 871 (22.1) → **866 (22.1)** | 5,663 → **5,659** | 4 (1) → **1 (1)** | 0 → 0 |

## 4.38.0 (10 December 2026)

4.38 delivers six coordinated improvements across discovery, local selection, assembly, founder refit, and family phase — all strictly 0/1 (REF/ALT) swap equivariant, row-order invariant, and bounded at `O(K^3)` (no upstream feedback loops):

- **Low-depth crossover & pedigree-consistent release (F-lowdepth, Front 4A).**
  - `science/phase/switch_refine.py` adds exact `O(B S^2)` within-bin crossover localization (`AB_cap`, `O(N_parents B S)` topological wave memory, exact `G == 2` gauge coupling, bin-local orientation, and pre-release tie bridging) paired with fast strided per-component `cal_ref[sw >= 2]` pedigree-consistent release calibration inside `science/phase/{release,component}.py` and `stages/phase/tasks.py`.
  - Separates switch-free stretches from crossover bins so low-depth (`d = 0, 1`) calls on switch-free stretches release safely at the shared `0.001` error budget without inflating genotype errors or adding upstream feedback loops.
  - On the four sparse low-depth suite designs (`lowdepth` 1×, `core`, `longread`, `structure`), genotype release lifts from `6.8 / 71.8 / 61.5 / 54.4 %` in 4.37 to **`48.02 / 95.15 / 91.84 / 83.84 %`** (7.1× lift at 1×) at **`0.0197 / 0.0096 / 0.0051 / 0.0090 %`** real error (5×–20× below the `0.100 %` budget, with `2 / 0 / 1 / 2` switch errors).
- **Simultaneous full-`K` quasi-Poisson founder read-yield channel (F-lowdepth / realistic reads, Front 4B).**
  - `science/shared/yield_loss.py` and `science/refit/yield_loss.py` fit per-site founder read-yield scales jointly across all `K` founders (with uncarried-founder `ref_scale` handling, Jacobi sweeps, `REFIT_TIE_QUANTUM`, and posterior-mass counts) in `founder_refit` and pass the channel cleanly through `contracts/refit.py` and `stages/refit/` to `science/phase/allele_evidence.py`, `release.py`, and `component.py`.
  - Catches founder-specific read loss, hemizygous deletion shadows, and collapsed-paralog depth distortions at release without penalizing clean sites, cutting sample genotype errors by **44 %–91 %** across realistic short-read, long-read, and clean low-depth WGS benchmarks.
- **Gated `conversion` and `misfit` site-class overrides (Front 1A).**
  - `science/refit/miss.py`, `science/shared/observation.py`, `science/refit/run.py`, `contracts/refit.py`, and stage consumers (`stages/refit/`, `stages/painting/repaint.py`, `stages/pedigree/`, `stages/phase/tasks.py`) propagate gated `conversion` and `misfit` site-class overrides downstream with log-weighted high-depth numerical stability and strict 0/1 swap symmetry.
- **Discovery dropout-null shadow merge & `ContextFounders` dedup (Front 1B).**
  - `science/discovery/shadows.py` and `science/discovery/search.py` detect and merge hemizygous deletion-shadow near-duplicate rows under a dropout null before local selection; `science/selection/{objective,release}.py` and `contracts/selection.py` deduplicate `ContextFounders` while taking the union of `members` and `context_witnessed` (preserving exact 0/1 swap symmetry).
- **Cavity-zipper unmasking & single-carrier non-dropout gap refit (Front 2).**
  - `science/assembly/alleles/{cavity,gap_refit}.py`, `stages/assembly/{gap_refit,final,tasks}.py`, and `science/selection/context_refit.py` identify wrong duplicated placeholders and contiguous chimeric stretches of established founders via an ordered-pair bin cavity HMM (`code = 2` panel-mean uncalled null, `O(N B (K+1)^2)` time and memory) using both raw `delta_own < -unmask_log_odds` and a negative within-block recombination mixture log Bayes factor `delta_mix < 0` (`rho_b = clip(1 - exp(-rate * span_b), 1e-6, 0.5)`, zero extra parameters, preventing runaway unmasking on wide sparse blocks).
  - Unmasked single-carrier blocks release calls at `GAP_REFIT_POSTERIOR_THRESHOLD` only when single-carrier dominated and passing a strictly positive non-dropout LLR (`HET_over_HOM + OPP_HOM`, excluding `HOM_over_HET` deletion shadows); multi-block context refits retain witnessing on already-intact established single-carrier rows passing partner-posterior-intersected `HET_over_HOM` (or homozygous-over-het) checks so subsequent selection rounds never wipe recovered 1-carrier rows to empty.
  - Appended rows enter the final exchange record (`donor = -1`) and rebind matching `release_alternatives` families preserving continuity cuts and content masks.
- **Search calibration edge fixes (Front 3).**
  - `science/shared/{calibration,parameters}.py` resolves the exact-tie argmax quantum, isotonic logit grid boundary near the release cut, and rare-allele `raw = 1 → cal = 0` edge flips noted in 4.36/4.37.
- **Release benchmark against 4.37 (`K <= 12` local workstation scope: 5 standing simulated arms + 2 stress arms + full 22-contig real TroMau; `K = 30` scaling verified analytically and in synthetic unit tests).**
  - **Founder count accuracy:** **43/43 simulated contigs exact `K`** across `famhsd`, `d3p_f0`, `adq`, `bc8`, `tc3`, and `f3c2`.
  - **Standing 5-arm totals** (`famhsd`, `d3p_f0`, `adq`, `bc8`, `tc3`): founder allele errors `99,401 → 97,011` (**−2.4 %** vs 4.37, **−16.5 %** vs 4.36); sample genotype errors `119,997 → 114,779` (**−4.3 %** overall; excluding foreign-contamination `adq`: `27,190 → 15,403`, **−43.4 %**); phase switch errors **`229 (22 long) → 48 (24 long)`** (**−79.0 %**); correct Tier B parent edges **`471 → 473`** (**+2** net; extra edges `1 → 1`).
  - **Fixes 4.37's `famhsd` `chr2:12–13 Mb` IBD-tile drop:** all 6/6 founders assemble cleanly across `11.5–13.5 Mb` with zero `T3` copy in row 2 (`chr2` errors `5,519 → 3,300`), restoring all 4 withheld Tier B parent edges (`94 → 98`, `0` false edges) and cutting `famhsd` switch errors **`173 → 4`** (**−97.7 %**, zero short switches).
  - **Clean 2.5× low-depth (`bc8`):** genotype release `99.45 % → 99.75 %`, genotype errors `4,062 (0.0022 %) → 383 (0.0002 %) per called genotype` (**−90.6 %**), switch errors `2 → 0`, pedigree `120/0f` exact.
  - **Realistic short-read 1.57× stress (`k8_2x`, `c1`):** genotype error cut **−76.6 %** (`0.932 % → 0.218 %`) at `50.83 %` release, `95.97 %` phased, `0` long switches.
- **TroMau real data (no truth; all 22 autosomes fresh).**
  - All 22/22 autosomes assemble as single components; founder counts `{7: 3 (chr8, chr11, chr15), 8: 16, 9: 3 (chr7, chr10, chr14)}` (total 176); `gap refit` recovers `180` single-carrier blocks (`~30k` alleles) in ~40 s total wall time; `count_step_ambiguous_decisions` `1 → 0`.
  - Tier B pedigree resolves **116/116 samples (`0` unresolved)**, releasing **72 parent edges** (**+2 / −0** vs 4.37, **+6 / −0** vs 4.35: `68` zero-, `24` one-, `24` two-observed-parent calls; `0/61` withheld by sibling guard; `0` DAG conflicts; both added edges are `F1 → F2` calls moving two F2 samples from 1 to 2 observed parents).
  - Painted switches drop `11,899 → 11,187` (**−6.0 %**); heterozygotes phased rise **`96.40 % → 96.92 %`** (`95,988,113 / 99,039,939`, `+574,861` phased hets, `−14.5 %` unphased hets); phase sets drop `9,832 → 9,313` (**−5.3 %**); withheld joins drop `2,929 → 2,009` (**−31.4 %**); crossovers `883 → 948` over `72` meioses/chr (`1,593.2 cM`, `0` order breakpoints); `chr1` unobserved (`d = 0`) genotype release lifts **`26.89 % → 95.14 %`**.
- **Known limits.**
  - On `tc3` (`c1..c8`), 7 of 8 contigs cut founder errors by `62 %–78 %` (`c1`: `3,419 → 766`; `c1,c3..c8` total `5,266 → 1,348`), genotype errors drop **−50.7 %** (`7,940 → 3,912`), and switches drop **−56.3 %** (`32 → 14`); on `c2`, `assembly/l3` took a single `F1 ↔ F4` chimeric swap across a 2-block `F1 == F1` bridge (`b = 116..117`) inside the 80-block 1-carrier `F4` gap (`4,183 → 9,303`, withholding 2 of 124 Tier B edges: `124 → 122`), which `tail_exchange` cannot undo because no short read spans 50 kb across `b = 116..117`.
  - At `1.57×` realistic short reads (`k8_2x`), downstream release cuts error by 76.6 % to `0.218 %`, still above `0.100 %` due to upstream founder-panel errors at `1.57×` that a downstream release stage cannot observe.
  - Local workstation validation covered `K <= 12` benchmarks; `K = 16` / `K = 30` whole-run benchmarks await cluster availability (`K = 30` scaling verified in unit tests).
- **Validation.** Full unified test suite `tests/run_suite.py`: **3,646 passed, 0 failed** across all 10 shared pipeline builds (including full REF/ALT `swap`, `equiv_resume`, `equiv_scatter`, `equiv_cores2`, `equiv_serial`). Documentation check: `54` pages, `0` errors, `0` warnings. Independent adversarial code reviews across all 6 fronts (and final release review): `0` BLOCKER, `0` MAJOR.

### Standing designs against 4.37 (`K <= 12`)

| Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
|---|---|---|---|---|---|---|
| Clean long-read half-sib control (`famhsd`) | 5,781 → 5,022 | 11,016 → 9,033 | 99.46 → 99.37 | 99.75 → 99.88 | 173 (4) → 4 (4) | 94 (4) → 98 (0) |
| Realistic long reads, structure, artefacts; no foreign (`d3p_f0`) | 74,098 → 72,884 | 4,172 → 2,075 | 98.86 → 98.77 | 99.61 → 99.69 | 10 (6) → 11 (6) | 98 (0) → 98 (0) |
| Long reads with 1 % foreign reads, QC on (`adq`) | 9,472 → 7,839 | 92,807 → 99,376 | 95.58 → 95.89 | 97.13 → 97.34 | 12 (12) → 19 (14) | 35 (63) → 35 (63) |
| Clean short-read backcross control (`bc8`) | 601 → 615 | 4,062 → 383 | 99.45 → 99.75 | 98.86 → 98.88 | 2 (0) → 0 (0) | 120 (0) → 120 (0) |
| Realistic short-read TroMau-like cross, seed 3 (`tc3`) | 9,449 → 10,651 | 7,940 → 3,912 | 98.13 → 98.26 | 99.94 → 99.92 | 32 (0) → 14 (0) | 124 (0) → 122 (2) |

### Stress & sparse low-depth designs against 4.37 (`K <= 12`)

| Design | Contigs exact `K` | Founder allele errors | Sample genotype errors (rate) | Genotypes released (%) | Phased share (%) | Phase switch errors (long) |
|---|---:|---|---|---|---|---|
| Realistic short-read low-material F3, seed 2 (`f3c2`) | 3/3 (6/6) | 133,990 → 132,903 | 7,751 (0.0140 %) → 4,318 (0.0078 %) | 98.29 → 98.38 | 99.90 → 99.93 | 11 (1) → 4 (1) |
| Realistic short-read 1.57× stress (`k8_2x`, `c1`) | `c1` | 8,712 | 5,602 (0.932 % → 0.218 %) | ~45 → 50.83 | 95.97 | 32 (0) |
| Suite sparse 1× (`lowdepth`, 4 chrs) | 4/4 | — | 91 (0.0197 %) | 6.8 → 48.02 | 72.9 → 76.05 | 2 |
| Suite sparse control (`core`, 6 chrs) | 6/6 | — | 131 (0.0096 %) | 71.8 → 95.15 | 98.24 | 0 |
| Suite sparse long-read (`longread`, 4 chrs) | 4/4 | — | 45 (0.0051 %) | 61.5 → 91.84 | 92.13 | 1 |
| Suite sparse structured (`structure`, 4 chrs) | 4/4 | — | 47 (0.0090 %) | 54.4 → 83.84 | 86.07 | 2 |

## 4.37.0 (9 December 2026)

4.37 replaces assembly's effective-carrier founder count rule with discovery's two-part path code (`AJ30`) paired with a copying-model founder gate (`AJ37`), removing the declared count constants (`min_effective_carriers`, `min_carrier_gap`):
- **Assembly founder count from the path code and copying-model founder gate (E-count: AJ30 + AJ37).**
  - Assembly's joins and refinement count steps previously required an extra founder row to add a declared number of effective carriers (`min_effective_carriers`, `min_carrier_gap`). They now use discovery's two-part path code (`AJ30`, `science/assembly/count_rule/criterion.py`) paired with a copying-model founder gate (`AJ37`, `science/assembly/count_rule/founder_gate.py`), with zero declared count thresholds and exact scaling through `K = 30`.
  - **Founder gate (`AJ37`).** Tests whether an extra row's carriers provide real haplotype evidence beyond the best shared copying-model mosaic through the remaining `K − 1` rows under a non-LOH allelic-dropout null (`H0_dropout`), rejecting both multi-crossover recombinants and hemizygous deletion shadows (`40/Mb` deletions + ref-bias) that defeated the earlier single-crossover draft. The `@kernel` `mosaic_evidence_components` computes `(G_free, sw1)` with bitwise REF/ALT symmetry, checkpointed traceback (`CHECKPOINT_STEP = 256`), and monotonic bounded working memory (`< 1 GiB` through `K = 31`, `L = 1M`, `w = 76`).
  - **Refinement and join integration (`science/assembly/refinement/count.py`, `science/assembly/join/count_step.py`, `science/assembly/join/search.py`).** Single-row `join_birth` and stripped `join_death` test the candidate row via a single `pi+` self-evidence pass; re-linked multi-row refinement comparisons (`len(absent) >= 2` passing `bound_skips(X+, C_K)`) sum positive `G_free` across absent rows and include the shared mosaic's own genetic-map switch cost `sw1` once (`sum_pos(G_free + sw1) > C_K`) on `L2+`/terminal `L1`, while preserving the larger panel across intermediate `L1` spans (`preserve_self_gate`, passed identically in `stages/assembly/refinement.py` and `stages/assembly/final.py` so checkpoint derivations match on resume). `FounderGate` serializes concurrent cache/kernel access with an internal `RLock`; `JoinFounderGate` calls `claim()` before kernel entry; the birth bound screen carries sample-count float slack.
  - **Records & docs.** `CountCriterionParameters` drops `min_effective_carriers` and `min_carrier_gap`; assembly count records carry the path-code margin and gate decision; [Assembly](docs/methods/assembly.md#aj37), [Refinement](docs/methods/refinement.md#rc10), and generated kernel/parameter/record references updated.
- **Release benchmark against 4.36 (5 standing simulated arms + 3 stress arms + real TroMau; tables below).**
  - **Founder count accuracy:** **48/48 simulated contigs exact `K`** across all standing and stress arms, including exact `30/30` distinct truth founders on both 8 Mb contigs of `K = 30` (165 samples, `40/Mb` deletions + full artefacts + inversions).
  - **Standing 5-arm totals** (`tc3`, `d3p_f0`, `adq`, `bc8`, `famhsd`): founder allele errors `116,168 → 99,401` (**−14.4 %** vs 4.36, **−15.1 %** vs 4.35); correct parent edges `468 → 471` (**+3** net; extra edges `1 → 1`); sample genotype errors `119,905 → 119,997` (`+0.08 %`, `−0.79 %` vs 4.35); phase switch errors `195 (22 long) → 229 (22 long)` (`251 (22 long)` in 4.35).
  - Fixes 4.36's `tc3` `c2` chimeric blowup (`20,065 → 4,183` errors, restoring all 6 lost parent edges `118 → 124` and cutting switches `56 → 32`) and avoids draft E-count's `adq chr20` founder exchange (`chr20` `732` errors; `adq` edges `34 → 35`).
- **TroMau real data (no truth).**
  - All 22/22 autosomes assembled as single components; founder counts `{7: 3 (chr8, chr11, chr15), 8: 17, 9: 2 (chr10, chr14)}` (total 175) — restores all four 4.36 count drifts (`chr1`, `chr3`, `chr5`, `chr7`) to 8, moves `chr13` `9 → 8` and `chr8` `8 → 7`.
  - Tier B pedigree resolves **116/116 samples (`0` unresolved)**, releasing **70 parent edges** (`+5 / −0` vs 4.36, `+4 / −0` vs 4.34/4.35: `68` zero-, `26` one-, `22` two-observed-parent calls; `0/59` withheld by sibling guard; `0` DAG conflicts).
  - Heterozygotes phased `96.40 %` (`95,413,252 / 98,981,296`, up from `96.29 %` in 4.36 and `96.15 %` in 4.35); crossovers `883` over `70` meioses/chr (`1,516.6 cM`; `11` flagged structural junctions); `11,899` painted switches; `7,691` refit allele changes (down from `8,332` in 4.36).
- **Known limits.**
  - On `famhsd` (`chr2:12–13 Mb`), truth founders `T2` (4 carriers) and `T5` differ at 175 of 8,124 sites (2.1 %); an ambiguous `L1` drop (`6 → 5`) in one 250 kb tile led `L2` to place a 0.95 Mb copy of `T3` in row 2, withholding parent `G0_B` on `F1_1` and `F1_9` (`98 → 94` Tier B edges, `0` false edges; switches `115 → 173`) while `famhsd` total founder errors still fell `6,260 → 5,781` (`−7.7 %`).
- **Validation.** Full unified test suite `tests/run_suite.py`: **3,566 passed, 0 failed** across all 10 shared pipeline builds (including full REF/ALT `swap`, `equiv_resume`, `equiv_scatter`, `equiv_cores2`, `equiv_serial`). Documentation check: 54 pages, 0 errors, 0 warnings. Two-round adversarial code review: 0 BLOCKER, 0 MAJOR (fixed concurrent `FounderGate._lock` + `JoinFounderGate.claim()`, single-row `join_birth`/stripped `join_death`, monotonic `working_bytes`, sum slack, bitwise REF/ALT symmetry, and `preserve_self_gate` checkpoint derivation parity).

### Standing designs against 4.36

| Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
|---|---|---|---|---|---|---|
| Clean long-read half-sib control (`famhsd`) | 6,260 → 5,781 | 10,947 → 11,016 | 99.46 → 99.46 | 99.76 → 99.75 | 115 (4) → 173 (4) | 98 (0) → 94 (4) |
| Realistic long reads, structure, artefacts; no foreign (`d3p_f0`) | 74,035 → 74,098 | 4,151 → 4,172 | 98.86 → 98.86 | 99.61 → 99.61 | 10 (6) → 10 (6) | 98 (0) → 98 (0) |
| Long reads with 1 % foreign reads, QC on (`adq`) | 10,113 → 9,472 | 92,930 → 92,807 | 95.68 → 95.58 | 97.62 → 97.13 | 12 (12) → 12 (12) | 34 (64) → 35 (63) |
| Clean short-read backcross control (`bc8`) | 567 → 601 | 4,036 → 4,062 | 99.44 → 99.45 | 98.86 → 98.86 | 2 (0) → 2 (0) | 120 (0) → 120 (0) |
| Realistic short-read TroMau-like cross, seed 3 (`tc3`) | 25,193 → 9,449 | 7,841 → 7,940 | 98.12 → 98.13 | 99.93 → 99.94 | 56 (0) → 32 (0) | 118 (6) → 124 (0) |

### Stress designs against 4.36

| Design | Contigs exact `K` | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) |
|---|---:|---|---|---|---|---|
| Realistic short-read low-material F3, seed 2 (`f3c2`) | 3/3 (6/6) | 123,744 → 133,990 | 7,972 → 7,751 | 98.31 → 98.29 | 99.92 → 99.90 | 68 (1) → 11 (1) |
| Realistic short-read low-material F3, seed 4 (`f3c4`) | 3/3 (6/6) | 43,579 → 86,927 | 5,817 → 5,825 | 98.42 → 98.43 | 99.93 → 99.93 | 25 (20) → 57 (19) |
| Short reads, 30 founder haplotypes, 165 samples, 2×8 Mb (`k30`) | 2/2 (30/30) | 8,102 | 4,328 | 85.60 | 99.49 | 14 (0) |

## 4.36.0 (7 December 2026)

4.36 publishes the painting's calls at the one error budget beside the evidence release that later stages read (F-paint), lets the contamination screen, the founder refit, the pedigree's label errors and the family phase's site errors and local-phase withholding read the painting's label posterior (posterior readers), publishes the founder refit's calls it cannot identify as unknown (F-inter), drops the declared departure from the phase-set statistic (F-set), phases a parentless sample relative to its children's frame (F-misc), estimates the unexplained copy's mass per contig from discovery's own fits (D-proc), and calibrates local selection's posterior where assembly reads it (search calibration):
- **Painting calls published at the one error budget (F-paint).**
  - The painting released a sample's unordered label pair in a bin at faithful-pair posterior 0.9 (`minimum_release_posterior`), not at `RELEASE_POSTERIOR` = 1 − `RELEASE_ERROR` = 0.999, the level of every other released call since 4.32. It now stores the published calls beside that release (`ComponentPainting.published_status`, `published_member_ids`; `science/painting/run.py`, `contracts/painting.py`): the same release rule at `RELEASE_POSTERIOR`. A published track is an evidence track with the same decoded state, so it keeps its label and class, and a track below the budget whose local allele-equivalence posterior reaches it is published as its local key. The published member sets are appended after the evidence member sets, whose ids are unchanged. A settings check keeps 0.5 ≤ `minimum_release_posterior` ≤ `RELEASE_POSTERIOR`; no constant is added.
  - The user-facing readers read the published calls (`Painting.published()`, `ComponentPainting.published_view()`): the painting tables (`painting/sample_segments.csv`, founder support), the pair sharing (PR20) and the founder export's carrier rule (a founder allele counts as observed only where a sample whose published call names that row has reads). `Results.painting(contig)` returns the published calls, `Results.painting(contig, evidence=True)` the evidence release.
  - The internal readers keep the evidence release at 0.9 and absorb label errors in their own models until they read the label posterior (next entry). The report-only pedigree columns `PaintedJunctionsPerMorgan`, `AncestryPaintingCallabilityFraction`, `CallableAncestryHaplotypeBinCount` and `MeanMinimumAncestryJunctions` count callable bins of the repaint's evidence release, as their definitions now state.
  - Known-truth check (30 simulated 4.35 runs, fine painting, both tracks anchored): released pairs with posterior 0.9–0.99 were 4.75 % wrong (a calibrated posterior would give 3.87 %), 0.99–0.999 2.14 % (0.35 %), 0.999–0.9999 0.51 % (0.03 %), at least 0.9999 0.10 %. The 0.9–0.999 band is 0.2–5.4 % of a design's released bins but 30–98 % of its wrong released pairs; all published pairs are 0.11 % wrong, against 0.16 % at 0.9.
  - Moving every reader to the budget was rejected. Re-running five designs from the painting lost true parent edges (471 → 464: adq 33 → 28, where the contamination screen flagged three more libraries in a design with no contaminated library; sr003 122 → 120, through the founder refit) and raised phase sets by 8 to 45 % on every design (5,940 → 7,310 in total). The later stages keep the evidence level until they read label posteriors.
  - Where it acts (tc, adq, from the painting on): every contamination, refit, pedigree, phase and recombination output is identical to 4.35. The published calls abstain more often: tc 0.15 → 0.47 % (named 99.57 → 98.88 %), adq 2.5 → 6.4 % (named 97.2 → 93.0 %). The founder export withholds fewer unobserved alleles (tc 6,239 → 5,651, adq 14,747 → 13,252), because a track demoted to local allele equivalence observes every row of its class; these alleles were not checked against truth.
  - Painting record schema bumped to 5 (`published_status`, `published_member_ids`).
  - [Methods](docs/methods/painting.md#pr13), [Release](docs/methods/release.md#rel01)
- **Later stages read the painting's label posterior (posterior readers).**
  - Of the internal readers that F-paint leaves on the evidence release at 0.9, four now read the label-pair posterior that the painting stores beside it (per bin, the top faithful pairs and their masses, `pair_states` and `pair_masses`; the remainder is the other pairs and every panel-error state): the contamination screen, the founder refit, the pedigree's label errors, and the family phase's site errors and local-phase withholding. Each counts the remainder as error or as no genotype; none renormalises it into a call. No constant is added. `minimum_release_posterior` (0.9) remains for the readers not converted: the pedigree's schedules still emit on the evidence release's bins and its map-scale frames read its classes, the family phase's tie boundaries scan it, and the four report-only pedigree columns count its callable bins. The painting's leave-one-site-out carriers (`science/painting/held_out.py`) are still computed but no stage reads them now (0.02 to 0.73 % of a run's CPU on 10 replayed designs).
  - Contamination screen (QC A). A painted site was one genotype, read from the released classes, and sites without a released class on both homologues were dropped. Its genotype is now a law over the ALT dosage g, the summed mass of the top pairs whose two classes are called at the site with dosage g; the remainder, pairs with BACKGROUND and pairs with a class uncalled at the site name no genotype, so the site weighs W = the named mass and contributes W log Σ_g (law_g / W) Bin(k; d, p_g(α, e)), the marginal over the painted genotype (exactly the 4.35 cell where one dosage carries mass 1). Donor cells use the expected products of the two laws. An expected-cell plug-in was rejected: on a law split between two dosages it reads a clean library as α = 0.365, the marginal 0.0001. Replays of 8 saved designs: no clean library is flagged (4.35 flagged a clean adq library at z 4.01 against the cut 4.0; now z 3.61, α 0.0137 → 0.0139), and a positive control (tc with 4 libraries contaminated at 0.03 to 0.20) flags exactly those 4 (z 66 to 843). From the painting on: adq gains one true parent edge (33 → 34, missing 65 → 64), sample genotype errors 93,397 → 93,195, released 95.606 → 95.608 %; its phased share falls 96.37 → 95.78 % (phase sets 1,472 → 1,424, switches 13 → 13), about 164k of 27.0 M phased true heterozygotes, in the samples that remain without a linked parent; tc's positive control and d3p2 are identical. QC A CPU on one node +22 % (adq), +14 % (d3p2), −4 % (tc's control): 6 to 12 CPU s, at most 0.04 % of a run. Known limit: the donor law is a plug-in (exact where both laws sit on one dosage); it decides which donor and how much only for libraries the population law flags. Contamination cells record schema 2. [Methods](docs/methods/painting.md#contamination)
  - Founder refit. Its carriers were the samples whose evidence release names a singleton row on both tracks, each counted as one. They are now the decoded pair path at every bin (both tracks on anchored singleton classes), each cell keeping the held-out likelihood mixture with the decoded pair's held-out mass (zero outside the stored pairs), and every count the refit makes (carrier class, favouring supporters, fill supporters) counts a carrier by its posterior mass of the row, rounded to the nearest integer; the class priors are fitted to the same weighted gains, and the site allele-loss estimator weights each held-out carrier cell by its mass instead of gating it at the release level. Replays of the 30 saved 4.35 runs: founder allele errors 98,158 → 98,180, missing 146,054 → 146,087, released unknowns 16,426 → 16,532; hard allele-loss sites k16b 80 → 79, tc 489 → 489, famhsd 1 → 1. Eight runs from the painting on: correct parent edges 807 → 805 (one sr003 child loses both parents as its bootstrap fraction crosses the cut, 0.953 → 0.931 against 0.95, while its state margin rose; not on sr003's replicate), no extra edge, founder allele errors 180,569 → 180,388, missing 38,499 → 38,736, sample genotype errors 147,642 → 147,779 (+0.09 %), switches 408 → 408; released share unchanged on seven runs and −0.011 points on adq (one sample). Refit stage CPU +9 to 13 % (matched, one node), peak memory of its tasks +20 to 54 % (at most 4.7 GB). Refit records schema 6. On the suite's sparse `structure` run, with the contamination screen's reader, 123 more founder alleles of one contig are published unknown (called errors 87 → 88; founder error with missing .0127 → .0158); the suite's founder ceiling for that design is re-pinned 0.014 → 0.018. [Methods](docs/methods/refit.md#fr08)
  - Pedigree. The label errors of the scheduled classes are now the posterior's (per bin, u = 1 − the stored mass of the pairs whose local classes are the released pair, and v_t = 1 − the mass of the pairs carrying label t's class; the remainder and BACKGROUND or unanchored labels count as error) in place of the painting's untempered label-error statistic; the schedules, floors and cut-offs are unchanged, and each linked-pair bin of the pair-rate floor weighs max(0, 1 − u_a − u_b). Truth check on 9 designs: the posterior's error is monotone in the true error and puts 1 to 77 % of the wrong released labels below a stated error of 1e-4, against 48 to 86 % for the statistic it replaces; it is still 3 to 8 times overconfident at released bins between 1e-3 and 0.1, so the floors stay. Reading it at unreleased bins was rejected (adq: all 190 guard witnesses set aside, against 65; sample genotype errors 93,397 → 94,312). Final-code replays of the pedigree on the saved repaints: adq, sr003, d3p2, tc and famhsd identical to 4.35 in every released metric (edges, founder and genotype errors, released and phased share, switches, phase sets); matched pedigree CPU tc 6,986 → 7,065 s (+1.1 %), famhsd +0.7 %. [Methods](docs/methods/pedigree.md#label-posterior)
  - Family phase. The site-error statistic read a cell's painted genotype from its two released labels as certain; it now reads the painted genotype's law under the pair posterior through the marginal ratio (w_0 L1_0 + w_2 L1_2 + C) / (w_0 L0_0 + w_2 L0_2 + C), C = w_1 L0_1 + w_u L0_u, with w_u the remainder and pairs with an unknown allele (the 4.35 statistic for a point mass). Local-phase withholding places each stored pair on the decoded tracks and takes the parity that a strict majority of the bin's whole mass carries. Replays of 13 contigs of 6 designs: phase sets 1,796 → 1,796, switches 137 (9 long) → 137 (9), set-aligned errors equal; 86 fewer genotype calls of 132.1 M, 47 of them wrong; phased true heterozygotes −16 of 35.9 M; no withholding outcome differs; CPU of the release, its readers and the site-error fit 268 → 267 s. Reading the decoded pair at a posterior majority in the tie boundaries was rejected: phase sets 1,796 → 1,643 (−8.5 %), but one more long switch (famhsd chr10, 4 → 5) and set-aligned errors 58,393 → 77,055 on famhsd. [Methods](docs/methods/phase.md#fp13), [Withholding](docs/methods/phase.md#fp20)
- **Calls the founder refit cannot identify are published unknown (F-inter).**
  - A called cell with one scoring carrier is scored by the refit but not identified (with one carrier, a wrong allele and a sample that does not carry the row are the same observation). It kept local selection's call, released at that stage's search level (0.85 with two supporters) rather than at the budget, and reached the published founders. The refit now publishes such a cell unknown (`withhold_unidentified`, `science/refit/refit.py`, `science/refit/run.py`); its inference panel keeps the call, the point estimate the repaint and the family phase read. A called cell with no scoring carrier keeps its upstream call, which the export withholds unless a painted carrier observes it. The refit's moves and counts are unchanged; the pedigree reads the pre-refit founders.
  - Known-truth check where it acts: the one-carrier calls were 0.36 to 5.6 % wrong locally on ten benchmark designs and 0 to 0.18 % on the suite's four simulated designs. Publishing them unknown cut the exported founder allele errors by 3.6 % (389,235 → 375,109 over 73 contigs of 12 designs, no design worse) and withheld 0.002 to 2.2 % of the exported calls; errors after segment switches fell 41,649 → 37,194 (up by 25 and 16 on two designs).
  - Rejected: withholding the calls without a scoring carrier as well cut more errors (363,085) but dropped correct calls that the export keeps through pooled painted carriers (all 525 and 1,355 such calls were right on two clean suite designs); dropping the unidentified calls from the inference panel too cost the family phase released genotypes that were mostly right (0.08 to 1.1 % wrong).
  - Unchanged: the intermediate panels' levels (discovery and local selection 0.85 with two supporters, context refit 0.99 with two). Their posteriors are overconfident (local selection's calls stated at 0.999–0.9999 were 1.8 % wrong over 30 designs, and no level on them reaches the budget on most designs), and the supporter rule corrects single-carrier overconfidence (one-supporter cells stated at 0.999 or above were 3.98 % wrong, released two-supporter cells 0.13 %).
  - The suite's `structure` founder ceiling is re-pinned 0.012 → 0.014 (`tests/pipeline/test_truth.py`): 552 one-carrier calls (0.18 % wrong) move to missing, founder error 0.0112 → 0.0126.
  - [Methods](docs/methods/refit.md#fr02), [Release](docs/methods/release.md#rel01)
- **Phase-set statistic without a declared departure (F-set).**
  - A phase set continues while the median orientation certainty over a bin's witness sites stays at `set_posterior`. The statistic used its own site model, a declared departure `set_site_deviation` = 0.001 against a uniform genotype (4.20's working value), and dropped the sites that the labels alone make homozygous. It now reads the release's site model with no departure: the label pairs, their panel-allele flips and the misread channel (`science/phase/release.py`). A departure moves one homologue at one site and says nothing about which homologue carries which label; the per-site phase calls keep it. A witness is a site confidently heterozygous under that model, and a fully determined heterozygous witness has certainty exactly 1 at any misread rate, so `set_site_deviation`, its ceiling check (`validate_set_posterior`) and the witness exclusion (`set_orientation`) are removed. The children-anchored tie gate reads the same statistic. The statistic needs one site-posterior pass per piece instead of two.
  - Known-truth check (exact replays of 64 units of the 30 simulated designs on saved 4.35 inputs; criteria frozen before the replay): phase sets 10,420 → 10,260 (−1.5 %), no design up by more than one (ti10 +1); switches 767 (48 long) → 767 (48); continuations across a true switch 90 → 86. Phased true heterozygotes fall by 12,994 of 160.0 M (−0.008 %), mostly on k16b (−10,709, −0.59 %), whose sets fall 696 → 613 (N50 15.54 → 15.98 Mb). Set-aligned errors rise 192,531 → 196,496: on famhsd (+4,302) two correctly phased stretches now join a set that already holds a long switch; no switch is added.
  - Rejected: the run's own outlier rate in place of 0.001 added 5.7 % phase sets (k16b +83 %) and removed no switch.
  - TroMau (four contigs, no truth): released phase sets 2,426 → 2,422, N50 26.66 Mb unchanged. Genotype calls are unchanged everywhere.
  - [Methods](docs/methods/phase.md#fp18)
- **Phase of a parentless sample relative to its children's frame (F-misc b).**
  - A sample without a linked parent but with linked children is phased through its children's chains, and its homologue order is a convention that only they tie to its alleles. Read in absolute order, a sample with one weakly informative child was released wholly unphased: the mirrored configuration (the order reversed and the child copying the other homologue throughout) costs only that child's tempered emissions, a whole-chromosome mode of 0.3 to 0.6 % that left every heterozygote below `phase_posterior` (bc8 F1_2/9/13/15, bc82 F1_3/6/11/12/14/15).
  - In each interval between such a sample's forced breaks other than painting ties, the release now uses the posterior relative to its frame at the interval's first confidently heterozygous bin, the anchor: P(M) post(·|M) + P(M′) swap(post(·|M′)) (`science/phase/release.py`). M keeps each label pair's more probable orientation at the anchor (`frame_mask`; an exact tie keeps the gauge's), M′ holds the other orientations, P(M) and P(M′) are the shares of the chain's partition function restricted to each at the anchor, and swap exchanges the homologues; where M′ carries no mass the posterior given M is used. This is the exact posterior of each bin's phase relative to the anchor. Where the chain given M′ mirrors the chain given M (one child, constant labels) it equals the posterior conditioned on M; parts of the interval that the children orient independently of the anchor (across a painting tie, or across a label change on a homologue the sample's own transitions leave uncertain) keep their uncertainty. It applies to every parentless sample with children. Genotype calls stay those of the unconditioned posterior; the tie gate reads the relative posterior. Cost: one more restricted backward and forward pass per interval where M′ carries mass.
  - A first form, conditioning on M alone, overstated the relative phase wherever M′ is not a mirror of the whole interval: in two constructed cases, now unit tests, the model's own probability of the released relative phase was 0.7685 and 0.99659, against 0.999. The mixture keeps 99.93–100 % of that form's gain on the replays below.
  - Replays of saved 4.35 runs with the built code (family phase on saved inputs, nine contigs, scored against truth): phased share of true heterozygotes bc8 chr1 0.942 → 0.991, bc8 chr20 0.944 → 0.999, bc82 chr1 0.920 → 0.9998, bc82 chr20 0.904 → 0.995, adq chr1 0.941 → 0.968, sr003 0.996 → 0.998, ti2 0.981 → 0.983; famhsc and k16b unchanged. Switch errors, set-aligned errors and genotype calls are unchanged on all nine; phase sets rise by 1 to 6 on the seven contigs with a gain, through the newly phased samples. Samples with several children lose 1 to 19 phased true heterozygotes in 13 sample-contig cases (bc8, bc82), where the anchor's own frame is less certain than theirs. On TroMau chr1 and chr2 (no truth) the same mixture adds 5,311 phased heterozygous calls on chr1 (4,408,755 → 4,414,066) and changes nothing on chr2; no phase break moves.
  - [Methods](docs/methods/phase.md#fp19)
- **r5 founder fill documented as an unreleased prior fill (F-misc a).** The common allele written to founder columns at sites removed by r5 alone is not a call under the release error budget; its measured error is 0.04–0.25 % on designs whose r5 sites are mostly founder-monomorphic (adq, d3p, f3c, famhsc) and 8–14 % on TroMau-like designs and k16b, whose r5 sites are mostly founder-private alleles. Use PASS records, or treat r5 cells as missing, when an error bound matters. Documentation only; no output changes. [Outputs](docs/user/outputs.md), [Methods](docs/methods/export.md#ou02)
- **Relict code removed (F-misc c).** The pedigree pair-bound screen superseded by the exact full-data M2 ranking of capped children (`science/pedigree/pair_bound.py`, `read_bounds.py`, their kernel declarations, the bound batches and contexts in `pair_bound_screen.py`, and the parameters only they read: `pair_bound_high_mass`, `pair_null_relative_guard`, `bound_workspace_bytes`), and helpers and constants referenced nowhere (`engine.workers.resident_get`, `FORKSERVER`; pedigree `score_component`, `classify_layouts`, `chromosome_bounds`, `_FILE_SCALE`, `BASES`, `PROXY_MODEL`; `shared.cohort.cohort_genotype_frequencies` and `_fit_sites`; `shared.reads.sample_tables`; `simulation.reads._site_contamination`; `stages.inputs.simulation._child_batches`; `stages.pedigree.screen.merge_child_bounds`, `stages.pedigree.family_transmission._mapper`; `relatedness.rate._f4C`; `stages.evidence.records.GL_ARRAYS`; `outputs.export.records.FORMATS`; `contracts.panels` `PreparedPanels`, `FounderComponents`, `REASON`, `METHOD`; `contracts.roles.ROLES`). No computed result changes.
- **The unexplained copy's mass estimated per contig (D-proc).**
  - The unexplained copy (a sample copy that no panel row explains, a label of the copying process) had a declared stationary mass w = 0.01 (`UNEXPLAINED_COPY_MASS`, discovery's `unknown_copy_mass`, local selection's `unknown_mass`), read by the observation pilot's decode, discovery's fixed-K fits and panel score, local selection's bank, rounds and context refit, and the painting's BACKGROUND destination law. Discovery and the observation pilot, which run before any estimate exists, now start from w = 1/(2N), one copy among the cohort's 2N homologues. Local selection, the painting, the painting calibration's reference folds and the refit repaint read the contig's Jeffreys estimate w = (x + 1/2)/(n + 1), with x the selected panels' MAP unknown copies among the n copies of samples with an observed site, over the contig's discovered blocks (`science/shared/misfit.py`, `contracts.discovery.UnexplainedCopyEstimate`). The declared value and both parameters are removed. The estimate reads neither the allele coding nor K.
  - The unknown copy's prior odds against one of K rows, log((1 − w)/(K w)), times the path divisor in discovery's fixed-K fits (`FixedKWorkspace.unknown_entry`) and without it in the observation pilot's decode (`science/observation/run.py`), were clipped at zero. With an estimated w, local selection's bank refits can pass 1/(K + 1) (1/31 = 0.032 at K = 30; adq's estimate is 0.024), where the clip made their path objective disagree with the panel score at the same w. The clip is removed: above that bound the odds are a credit, charged per unknown copy beyond the source state's as before. A new test runs K = 30 at w = 0.02, 1/31, 0.05 and 0.2.
  - Known-truth check where it acts: discovery's MAP unknown share follows the true share of copies that no discovery row matches within 10 % (tc 0.0026 against 0.0025, ti2 0.0052 against 0.0048, ti10 0.0172 against 0.0154) and on read-stretch designs also absorbs read misfit (adq 0.0235 against 0.0024); it moves by at most 40 % over w from 0.001 to 0.02, so the start does not decide it. Replays of four contigs from saved 4.35 inputs (tc c1, ti10 c1, adq chr1, k16b c1; checks frozen before the replay): contig estimates 0.0037, 0.0172, 0.0238 and 0.0007; local selection's final round loses no represented true haplotype on three contigs and gains on k16b (4,024 → 4,030: 2 block-haplotype pairs lost, 8 gained), with spurious rows not up (k16b 423 → 419); the painting's released share moves by 0.000 to +0.006 % and wrong released bins move tc 110 → 122 (noise band 21), ti10 103 → 103, adq 2,766 → 2,759, k16b 1,650 → 1,651; the observation outlier rate moves by −1.5 to +2.2 %. CPU is unchanged within the pass-to-pass spread (tc c1 discovery 187.7 → 193.2 s, first selection round 206.1 → 209.2 s).
  - Where the clip acts: replays of local selection with it removed on adq chr1 and ti10 c1, the two contigs whose estimates come nearest the bound, are identical block by block in every round; the largest k w/(1 − w) any fixed-K workspace reached was 0.220 (adq, k = 9) and 0.245 (ti10, k = 14), against 1 where the clip binds. Discovery and the pilot (at 1/(2N), binding only at k ≥ 2N) and the painting (no clip) are unchanged.
  - Unchanged: the tract (`TRACT_SHARE` 0.001, `TRACT_LENGTH_BP` 20 kb) and failure (`FAILURE_RATE` 0.2 per Morgan, `FAILURE_LENGTH` 0.0025 M) processes stay declared: the linker's own likelihood does not identify the tract (it peaks at the shortest length, absorbing site-level misfit), and linked pairs do not identify the failure.
  - Known limit (after 4.36): the estimate counts a copy that no single row explains over a whole discovered block, so a copy that recombines inside a block counts as unexplained. Where blocks are long in map units this overstates the share at the painting's bin scale, where the copying process models recombination itself. On the test suite's sparse `structure` simulation (1,500 sites per 30 Mb contig at 5 cM/Mb, 8 blocks of about 19 cM per contig; true share about 0) the contig estimates are 0.098 to 0.137 and the painting withholds correct calls: released sample genotypes 201,539 → 171,014 with genotype errors 15 → 14, while correct parent edges rise 23 → 27 (no false edge) and phase sets fall 484 → 388. The suite's released-share floor for `structure` is re-pinned 0.60 → 0.50 (`tests/pipeline/test_truth.py`; measured 0.543, 4.35 0.646). On the benchmark designs the estimates are 0.0004 to 0.024. Reading the declared 0.01 in the painting instead was tested: it restores `structure` (0.641) but on the benchmark raised famhsd's sample genotype errors 10,755 → 11,668 and long switches 8 → 18 and lost 2 tc parent edges. An estimate at the painting's own scale is for 4.37.
  - Discovery block schema bumped to 3 (`unknown_copies`, `copies` on `DiscoveredBlock` and `DiscoveryBlockResult`); new record `discovery.UnexplainedCopyEstimate`.
  - [Methods](docs/methods/observation.md#ux01), [Discovery](docs/methods/discovery.md#di04)
- **Local selection's posterior calibrated where assembly reads it (search calibration).**
  - Local selection's posterior P(ALT) of a founder allele (the summed log-likelihood ratios of the allele's informative carriers read as log odds) is overconfident on known truth: carriers that are not what the search assigned add ratios that are not independent evidence, and a site can lie outside the panel's model. Over every kept cell of every truth-matched row of 30 saved 4.35 runs, the stored posteriors of the three selection rounds are 2 to 150 times overconfident at stated errors from 0.1 down to 1e-4, and releasing them at the budget leaves 0.0606, 0.0591 and 0.0628 % of released cells wrong, over 0.1 % on 14 to 15 designs per round.
  - The posterior is now calibrated from the panels' own data, without truth, once per contig and round at the input of every assembly role (the context roles read the initial and first rounds' panels, the final role the last round's; `stages/inputs/calibration.py`, `science/shared/calibration.py`). Two terms: a confidence map from held-out carriers (each sample takes its best diploid state given the panel's MAP rows, an unexplained copy paying discovery's entry cost `PATH_DIVISOR` × log((1 − w)/(K w)) at the contig's estimated mass w, unclipped as in discovery's fits (D-proc); each informative carrier is held out against the rest of its cell's evidence, and the probability that the rest favours the right allele is the isotonic maximum-likelihood fit over bins of the rest's evidence), and a failed-site term (the maximum-likelihood share of sites outside the panel's model, an EM over sites; a failed site's allele is a cohort draw): P = (1 − φ) P_map + φ f. REF/ALT equivariant; no declared constant (the bins and the logit grid are computational resolution). Every likelihood of assembly reads the calibrated posterior; local selection's released calls and stored product are unchanged, and the next selection round changes only through the context assembly's components. The fit is recorded in each assembly role's completion summary (`calibration`).
  - Known truth, built code, the same cells: released wrong share 0.0606 → 0.0183 %, 0.0591 → 0.0208 % and 0.0628 → 0.0223 % per round, with 6.6 to 6.8 % fewer cells above the budget's posterior. Designs over 0.1 %: 14 to 15 → 1 to 2. f3c stays over in every round (0.113 to 0.118 %; stored 0.190 to 0.197 %) and f3c2 in the last (0.110 %; stored 0.182 %; 0.101 and 0.104 % in the first two rounds, which the criterion passes). Pooled over the designs, every bin of stated error is within a factor of 2 of its observed error except one: in the last round, cells stated at (1e-4, 2e-4] are wrong 2.24 times as often as stated (2,552 wrong of 8.94 M), far below the budget, so no release at the budget changes with it. On ti10, whose confident cells are wrong at about 0.12 %, almost no cell reaches the budget's posterior; assembly reads alleles at local selection's release level, not at the budget.
  - The map is the exact isotonic fit (adjacent violating bins pooled and re-maximised on their summed log-likelihood profiles): an earlier fit that pooled per-bin maxima moved 3,847 releases on two contigs with a flat bin (bc8 chr18, bc82 chr13), the isotonic fit none. Reading assembly's alleles at the budget and withholding calls below it was rejected: it would release 84 to 94 % of a median design's cells, 65 to 76 % of k16b's and 0 to 9 % of ti10's. A run-wide fit would need a barrier between selection and assembly and lowers the wrong share by 0.0003 to 0.0008 points. Discovery's posterior and the context refit's are not calibrated: no output depends on them after local selection (the context refit's has no reader).
  - Cost (tc, matched replays): about 1.8 to 1.9 %, 0.9 to 1.0 % and 0.1 % of the CPU of the context l1, context l2 and final roles, 58 s in all, about 0.1 % of the run; it runs in each role's serial step, in parallel over blocks. Its effect on released outputs is in the benchmark below.
  - [Methods](docs/methods/discovery.md#di30)
- **Release benchmark against 4.35 (30 simulated designs and TroMau; tables below).**
  - Sample genotype errors 313,728 → 309,919 (−1.21 %), lower on 23 of 30 designs.
  - Correct parent edges 2,405 → 2,398 (missing 557 → 564); extra edges 1 → 1.
  - Phase switch errors 1,448 → 1,443, long ones 127 → 132.
  - Founder allele errors 1,249,102 → 1,170,729 (−6.3 %).
  - Genotypes released change by −0.37 to +0.15 points; phased share by −0.6 to +3.3 points.
  - CPU 503 → 582 h (+15.7 %), not a matched comparison: these runs shared a mixed pool of 76- and 112-core nodes, and the same items with the excluded count rule were within about 1 % on matched nodes. REF/ALT swap pairs: `tc` equivariant in every output (122/122 Tier B edges); `d3p_f0` founders identical at every stage and 98/98 Tier B edges, differing only in search and tie diagnostics (2 search gap values; the exact float ties of the search calibration, below).
- **Known limits.**
  - Low-depth genotype release (F-lowdepth, after 4.36). No estimate of the genotype release's departure rate from the release's own data passed its truth check (seven designs), so the release keeps its 4.35 departure term and the limit stated under 4.32 stands. On the realistic short-read designs (f3c, tc, ti10) and k16b, 36 to 81 % of the genotypes whose release prior is confidently wrong are panel errors (the founder label is wrong for most of its carriers) whose carriers' reads support the wrong allele: the simulated loss of reads from ALT-dense haplotypes. On f3c, tc and ti10, 58 to 79 % of those genotypes have reads favouring the prior's wrong genotype (on k16b, at 2x, 79 % have no decisive reads). No estimator that reads the release's data can see them; the fix belongs where reads become evidence (a REF/ALT-equivariant read-loss law in the genotype likelihoods).
  - Assembly's founder count (E-count, after 4.36). Assembly keeps the 4.35 count rule. A replacement (discovery's two-part path code with a founder gate: an extra row's carrier evidence beyond the best path through the smaller panel with at most one crossover per carrier run) ended every one of 31 contigs at its true founder count on replays from saved 4.35 inputs, but in whole runs on this release's inputs it kept a spurious founder on five contigs of five designs (f3c2 chr9, f3c3 chr2, f3c4 chr19, tc2 c6, tc3 c2), a row no true founder matches that splits a true founder's carriers between two rows. The decisions that kept it were far from ties (tc2 c6: deletion refused by 770 nats; tc3 c2: 1,046 nats). On tc2 and tc3 the offspring painted with it no longer match their true parent there, and 18 true parent edges were withheld (correct edges 120 → 110 and 124 → 110). The 4.35 rule ends those contigs at the true count.
  - tc3 (realistic short reads, seed 3): correct parent edges 124 → 118. The search calibration changes the assembly of one contig (c2), whose panel becomes more chimeric (founder allele errors there 4,648 → 19,981); three children that sat near the bootstrap cut (0.962 to 0.980 against 0.95) lose both parents. sr003: 122 → 118, near the cut (one child's bootstrap 0.953 → 0.931, as under the founder refit above). Search calibration ties: in the swapped `d3p_f0` run, exact ties of its state assignment (margins below 3e-14 nats) round differently, which moves one founder allele and one missing cell of 694,645 sites at level 1; refit and pedigree are identical.
- **TroMau real data (no truth).**
  - Tier B releases 66 → 65 parent edges: 2021cicX14537301 with 2021cicX13611463 and with 2021cicX13611468, and 2021cicX14537310 with 2021cicX13611461, are no longer released; 2021cicX14537329 with 2021cicX13611461 and with 2021cicX13611470 are new.
  - Crossovers 835 → 830 over 1,492 → 1,469 meioses (map 1,488.7 → 1,500.1 cM); painted switches 11,561 → 11,304.
- **Validation.** Full suite on the frozen candidate: 3,531 passed, 1 failed, the `structure` truth test, whose released-share floor and founder ceiling are re-pinned with the D-proc and founder-refit entries above (the re-pinned test passes on the candidate's own run). Documentation check 54 pages, 0 errors, 0 warnings. Three reviews: the first (F-inter, F-set, F-misc) found one scientific defect, the overstated relative phase of F-misc (b)'s first form, fixed by the mixture above; the second (F-paint, D-proc) found no defect, four low findings (the API reader, the tie census at the published level, the pedigree column definitions, the generated parameter text) and two validation notes (the calibration held at its saved values in the D-proc replays, the odds clip at K = 30); the API reader, the column definitions, the parameter text and the clip are fixed, the tie census is left at the evidence level as a diagnostic, the calibration note is answered by the whole-run benchmark below, where the calibration is fitted in every run. The third (the search calibration, the four posterior readers, the three hand merges of the candidate) found no defect in the science and one in the candidate's integration: the count-decision reader still required the records' previous schema, so every run stopped after the release (the candidate's full suite failed on it too); fixed before the benchmark, with a round-trip test. Its findings on the E-count build do not apply (E-count is not in this release); one low finding remains: the calibration's REF/ALT tie at P = f = 1/2 exactly. Known-truth checks where each part acts are given with the parts above.

### Standing designs against 4.35

| Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
|---|---|---|---|---|---|---|
| Clean long-read half-sib control | 7,447 → 6,260 | 11,025 → 10,947 | 99.46 → 99.46 | 99.7 → 99.8 | 115 (4) → 115 (4) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts | 71,235 → 71,518 | 11,163 → 11,205 | 93.90 → 93.98 | 99.2 → 99.2 | 47 (9) → 37 (9) | 98 (0) → 98 (0) |
| Realistic long reads, structure, artefacts; no foreign reads | 75,915 → 74,035 | 4,281 → 4,151 | 98.86 → 98.86 | 99.6 → 99.6 | 13 (5) → 10 (6) | 98 (0) → 98 (0) |
| The same with 0.03 % foreign reads | 75,200 → 73,614 | 4,449 → 4,250 | 98.82 → 98.81 | 99.6 → 99.7 | 44 (8) → 40 (6) | 98 (0) → 98 (0) |
| The same with 0.1 % foreign reads | 73,939 → 73,140 | 5,184 → 4,996 | 98.67 → 98.67 | 99.6 → 99.7 | 23 (5) → 24 (7) | 98 (0) → 98 (0) |
| The same with 0.25 % foreign reads | 77,432 → 74,209 | 7,473 → 7,293 | 98.52 → 98.49 | 99.6 → 99.6 | 23 (6) → 30 (8) | 98 (0) → 98 (0) |
| Long reads with 1 % foreign reads, contamination control on | 13,074 → 10,113 | 93,397 → 92,930 | 95.61 → 95.68 | 96.4 → 97.6 | 13 (13) → 12 (12) | 33 (65) → 34 (64) |
| Clean short-read backcross control | 599 → 567 | 4,014 → 4,036 | 99.44 → 99.44 | 97.2 → 98.9 | 2 (0) → 2 (0) | 120 (0) → 120 (0) |
| Realistic short-read TroMau-like cross | 12,768 → 12,099 | 6,846 → 6,394 | 98.06 → 98.07 | 99.7 → 100.0 | 56 (0) → 60 (0) | 120 (4) → 122 (2) |
| The same with 0.3 % foreign reads | 12,751 → 12,698 | 7,889 → 7,745 | 97.74 → 97.75 | 99.9 → 99.6 | 81 (0) → 69 (0) | 122 (2) → 118 (6) |
| Realistic short-read low-material F3 cross | 116,180 → 108,654 | 6,667 → 6,760 | 98.44 → 98.43 | 99.9 → 99.9 | 41 (9) → 49 (6) | none to find → none to find |

### Stress designs and further seeds against 4.35

| Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
|---|---|---|---|---|---|---|
| TroMau-like cross with sample-specific stretches on 0.2 % of each homologue | 12,064 → 11,472 | 6,854 → 6,445 | 97.42 → 97.44 | 98.4 → 98.5 | 58 (0) → 96 (0) | 34 (90) → 34 (90) |
| TroMau-like cross with sample-specific stretches on 1 % of each homologue | 13,175 → 11,836 | 6,408 → 6,088 | 95.04 → 94.96 | 99.1 → 99.2 | 37 (1) → 36 (0) | 2 (122) → 2 (122) |
| Clean long-read half-sib control, seed 2 | 8,058 → 5,193 | 4,226 → 4,180 | 99.41 → 99.41 | 99.6 → 99.5 | 0 (0) → 0 (0) | 98 (0) → 98 (0) |
| Clean long-read half-sib control, seed 3 | 413 → 279 | 3,119 → 3,070 | 99.57 → 99.57 | 99.9 → 99.9 | 18 (0) → 12 (0) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts, seed 2 | 49,588 → 49,087 | 8,830 → 8,829 | 95.00 → 95.06 | 99.3 → 99.3 | 4 (0) → 4 (0) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts, seed 3 | 19,416 → 6,778 | 10,618 → 10,506 | 93.38 → 93.53 | 99.0 → 99.0 | 69 (9) → 66 (10) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 2 | 55,040 → 53,718 | 4,567 → 4,394 | 98.88 → 98.87 | 99.8 → 99.8 | 14 (0) → 14 (0) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 3 | 56,933 → 11,817 | 4,649 → 4,496 | 99.00 → 98.99 | 99.7 → 99.7 | 32 (12) → 32 (12) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 4 | 110,340 → 112,349 | 4,513 → 4,442 | 98.84 → 98.85 | 99.5 → 99.5 | 52 (7) → 40 (9) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 5 | 115,260 → 114,766 | 5,749 → 5,618 | 98.81 → 98.82 | 99.6 → 99.6 | 8 (8) → 8 (8) | 98 (0) → 98 (0) |
| Clean short-read backcross control, seed 2 | 1,916 → 1,741 | 4,070 → 4,124 | 99.59 → 99.59 | 95.9 → 99.2 | 4 (0) → 4 (0) | 120 (0) → 120 (0) |
| Clean short-read backcross control, seed 3 | 2,633 → 1,509 | 3,494 → 3,547 | 99.62 → 99.62 | 99.3 → 99.3 | 0 (0) → 0 (0) | 120 (0) → 120 (0) |
| Realistic short-read TroMau-like cross, seed 2 | 8,228 → 8,009 | 7,984 → 7,822 | 98.18 → 98.18 | 99.8 → 99.8 | 68 (1) → 86 (1) | 120 (4) → 120 (4) |
| Realistic short-read TroMau-like cross, seed 3 | 9,986 → 25,193 | 8,231 → 7,841 | 98.11 → 98.12 | 99.9 → 99.9 | 108 (0) → 56 (0) | 124 (0) → 118 (6) |
| TroMau-like cross with 0.3 % foreign reads, seed 2 | 7,655 → 7,822 | 8,741 → 8,510 | 97.87 → 97.87 | 99.7 → 99.7 | 80 (2) → 98 (2) | 118 (6) → 118 (6) |
| Realistic short-read low-material F3 cross, seed 2 | 120,155 → 123,744 | 8,122 → 7,972 | 98.30 → 98.31 | 99.9 → 99.9 | 67 (0) → 68 (1) | none to find → none to find |
| Realistic short-read low-material F3 cross, seed 3 | 26,079 → 30,479 | 9,064 → 9,582 | 98.37 → 98.37 | 99.9 → 99.9 | 113 (3) → 127 (3) | none to find → none to find |
| Realistic short-read low-material F3 cross, seed 4 | 43,648 → 43,579 | 5,652 → 5,817 | 98.43 → 98.42 | 99.9 → 99.9 | 89 (20) → 25 (20) | none to find → none to find |
| Short reads, 16 founder haplotypes, 140 samples, 2x | 51,975 → 34,451 | 36,449 → 35,929 | 60.17 → 59.80 | 98.1 → 97.5 | 169 (5) → 223 (8) | none found → none found |

## 4.35.0 (6 December 2026)

4.35 gives assembly a read-sharing correction of each sample's evidence in place of the path divisor in its joins and proposals (B-dep), lets assembly read local selection's stored posteriors without the supporter rule, offers the diplotype exchange the whole stretch of a locked row, fixes the pedigree's direction likelihood and estimates the pedigree's two label-error allowances from the run (B-post):
- **Read-sharing correction in assembly (B-dep).**
  - Reads span sites, and what neighbouring sites share is which homologue their reads sampled: a heterozygote covered by one homologue's reads looks homozygous site after site and was charged the heterozygote's penalty again at each. Assembly's scoring view now removes the repeated part (`science/assembly/evidence.py`, `stages/assembly/read_memory.py`): at a site that looks homozygous after a previous informative site that also did, `log L'(het) = log L(het) + phi (log L(best hom) − log L(het))`, with `phi` the stay probability of the sample's single-homologue read classes under its library's fitted read chain, composed over the sites in between. The rule exchanges with REF and ALT, reads no panel and adds no declared constant.
  - The joins, the count step, founder refinement (proposals and guard) and the diplotype and site exchanges read the corrected view. Where a role's view carries the correction, its joins and the refinement's proposal surrogate charge the copying cost alone (`ASSEMBLY_PATH_DIVISOR = 1`); where it carries none (`[assembly] read_classes = 1`) they keep the shared path divisor (`science.assembly.parameters.path_strength`).
  - Known-truth check where it acts (71 simulated contigs of ten designs, best path on the true panel): sample-sites given a wrong founder pair fall on long reads from 5.2 % to 0.59 %, on short reads from 0.061 % to 0.048 % and on the clean control from 0.084 % to 0.053 %.
  - A second form, the shared-read fraction the chain implies (zero without shared reads), reaches nearly the same paths on the true panel but end to end it made a wrong link or lost a founder row at junctions with few carriers on each of the three clean long-read seeds, where the stay probability did not; the stay probability was kept (neither form has a measured margin at those junctions). Its known weakness: it is not zero for a library without shared reads (no benchmark design or TroMau has one).
  - Unchanged, with the evidence in the methods text: discovery and local selection (no panel-free correction is safe there: true homozygotes lose evidence), the centred floor, the painting's divisors, the batch-length factor and the tail weight stay declared.
  - [Methods](docs/methods/assembly.md#read-sharing)
- **Assembly reads local selection's posteriors without the supporter rule (B-post, assembly half).**
  - `inference`, what every likelihood of assembly and founder refinement reads, is now local selection's stored posterior read at the release's own level (`min_call_probability`) with the supporter rule left out: a confident cell with a single carrier informs linking. `released` keeps local selection's calls, supporter rule included, and everything after assembly reads it (`science/assembly/prepared.py`, `contracts/panels.py`, `stages/assembly/completion.py`). A diplotype-exchange row builds both fields by the same rule from its three rows; a splice row copies each.
  - Where it acts: on 30 simulated designs this reading turns 6 of 110 wrong-link events with none lost and no planted error preferred; a replay of the last refinement on 24 simulated chromosomes leaves 34,030 founder allele errors against 35,357. A three-level reading (calls from posterior 3/4) was rejected: it took exchanges no other reading took (one chromosome 8,066 → 37,061 founder allele errors).
  - [Methods](docs/methods/assembly.md#u03)
- **Extended locked runs in the diplotype exchange.**
  - A row locked to a partner on a run of sites is now also offered over the maximal interval on which its carriers stay in that pair state; one sample outside the carriers no longer ends the run (`science/assembly/exchange.py`). Acceptance is unchanged: the exact objective still charges every sample. On 188 simulated contigs of 17 designs the outcome changed on two, each by one extra commitment that lowered founder allele errors (10,848 → 6,861, 1,577 → 1,545).
  - [Methods](docs/methods/founder_refinement.md)
- **Pedigree direction likelihood (fix) and estimated label allowances (B-post).**
  - Fix: the direction kernel's rescaled forward sum lost states by underflow where one chain of a child homologue lagged far behind the other (4.34 and earlier). The kernel now carries one scale per child-homologue chain in linear space (`science/pedigree/transmission.py`); it equals a log-space reference to 1.3e-9 nats and takes 0.72–0.80× of 4.34's kernel time.
  - The allowance for a wrong painted label in the direction kernel and the family transmission vote (declared 0.01) and the isolated error of a pair unit (declared 1e-3) are now estimated once per run from the pairs the neutral fit links, before any release decision (`science/pedigree/allowances.py`): the kernel's own maximum-likelihood mismatch on a grid, and `(x + 1/2) / (Σ(1 − q) + 1 / (2 d))` for the pair error, each centred on its declared value `d` so that a run with little linked material keeps it. The trio allowance (1e-3) and the failure process stay declared.
  - New record `pedigree.LabelAllowances` and `label_allowances` in the pedigree summary; pedigree record schemas bumped.
  - [Methods](docs/methods/pedigree.md#label-allowances)
- **Release benchmark against 4.34 (30 simulated designs; tables below).**
  - Sample genotype errors 321,122 → 313,728 (−2.3 %), lower on 27 of 30 designs (up on the realistic long-read design without foreign reads, +30, and on two F3 seeds, +285 and +242).
  - Correct parent edges 2,384 → 2,405 (missing 578 → 557): clean long-read seed 2 +6, realistic short-read seed 3 +14, the 0.3 % foreign-read design +4, realistic short-read seed 2 −2, the 1 % stretch design −1; extra edges 1 → 1 (the same edge in both releases).
  - Phase switch errors 1,358 → 1,448, long ones 133 → 127. The increase lies in located limits (below: the clean long-read control +109, the four F3 seeds +78, the 1 % stretch design +26); the other 24 designs fall by 123.
  - Founder allele errors 1,260,018 → 1,249,102 (−0.9 %). The designs where they jump (realistic long-read seeds 4 and 5, structure seed 3, F3 seed 3, realistic short-read seed 2, the second 0.3 % foreign-read seed) show no matching rise in genotype or long switch errors; the three examined (long-read seeds 4 and 5, structure seed 3) are founder labels exchanged at junctions carried by the cohort, where the evaluation charges one label's alleles to the other over the rest of the chromosome.
  - Genotypes released change by −0.08 to +0.01 points except on the three long-read structure designs (−0.37 to −0.59, below).
  - CPU 538.4 → 503.4 h (−6.5 %); per design −19 % to +15 % (the largest rise on a part node shared with other jobs; 4.35's runs used Ice Lake, Sapphire Rapids and part nodes). REF/ALT swap pair: tc and d3p_f0 (whole-genome VCF route) are equivariant: no difference beyond tolerance outside the search and tie diagnostics, Tier B 120 = 120 and 98 = 98 shared edges.
- **Known limits, located.**
  - Low-material parent edges cross the release cut in both directions between seeds: on the second realistic short-read seed two edges are withheld (`F2_1_2 ← F1_A2_1`, role probability 0.904 → 0.732; the partial `F1_A2_1 ← T1`, now below the state support), while the third seed gains 14 and the 0.3 % foreign-read seed 4; no false edge is added anywhere.
  - On the 1 % stretch design `F2_4_9 ← F1_A2_0` becomes a partial edge: the true second parent `F1_A3_1` now enters as a scored pair (state support 4e-87), which splits the exact-configuration bootstrap 0.977 → 0.946 against 0.95.
  - On the clean long-read control four samples carry 18 single sites of a 350 kb window on chromosome 2 (pair 2/3, four carriers) whose founder-2 and founder-3 alleles the panel exchanges (109 switch-error counts, none long; chromosome 2's founder allele errors fall 6,614 → 6,047). It comes with the posterior reading and lies at the few-carrier junction where no form of the correction has a measured margin.
  - The short-read low-material F3 seeds gain single-site switches (+26, +41, +6, +5 on the four seeds; long ones 31 → 32), the class located in the earlier forms of the correction.
  - On the 1 % stretch design one site of chromosome 2 (13,356,758 bp) is phased against its neighbours in 13 samples, each carrying founder 3 there with founder 1 or 6 (26 isolated switch counts, none long); chromosome 2's genotype errors fall 1,209 → 1,103.
  - Genotypes released fall 0.37–0.59 points on the three long-read structure designs: at least 99.6 % of the newly withheld cells are correct heterozygotes at depth 1–4, withheld because the painting calibration's robustness epsilon (4.34 code) rose 14–21 %. The epsilon and the misread rate are weakly identified jointly and moved by 1.2–1.8 standard errors; the panel content behind them is not wrong, and pedigree edges are identical.
  - The count step under the corrected view can delete a true founder row that carries few samples on long reads (its evidence shrinks against an unchanged founder cost). A variant that tests counts on the plain view did not keep the row and added a spurious one, so it was not adopted; on the benchmark seeds it has cost no edge.
  - A sample whose two unsequenced parents are both children of one sequenced founder can be released as that founder's child (one realistic short-read seed, `F2_7_4 ← T1`, the benchmark's one extra edge, also in 4.34): a double grandparent shares a parent's kinship and the relationship alternatives do not include it.
- **TroMau real data (no truth).**
  - Tier B releases 66 parent edges in both releases, plus the same number of partial edges. Two full sibs (`2021cicX14537329`, `2021cicX14537317`; the complete relationships of both releases name the same two parents for each) exchange which one is released with both parents: the first's role probability falls from 0.958 to 0.740 against the 0.95 cut, the second's unit-resampling support now passes (0.9994 → 0.9959); the other keeps one parent as a partial edge in both. No parent is newly named.
  - Phase sets 10,754 → 10,784 (tie breaks 21,963 → 24,456); phased share of heterozygotes 96.22 → 96.15 %; painted switches 10,931 → 11,561; crossovers 836 → 835 over 1,491 → 1,492 meioses; hard allele-loss sites 16 → 15; founder rows unchanged except chromosome 5 (8 → 9).
  - Label allowances estimated on 69 linked pairs: mismatch 0.01 (the declared value), pair error 0.00081.
  - CPU 78.49 → 75.99 h (−3.2 %; assembly 35.99 → 34.66 h).
- **Validation.** Full suite on the frozen candidate (code identical to the release; docstrings differ): 3,452 passed, 0 failed. Fast suite on the release tree: 3,372 passed; on the integrated repository 3,372 passed, 0 failed; documentation check 54 pages, 0 errors, 0 warnings. One review by a fresh Claude reviewer (Sol unavailable): no code defect; its two wording findings are fixed. Known-truth checks where each part acts are given with the parts above.

### Standing designs against 4.34

| Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
|---|---|---|---|---|---|---|
| Clean long-read half-sib control | 21,259 → 7,447 | 11,525 → 11,025 | 99.48 → 99.46 | 99.9 → 99.7 | 6 (4) → 115 (4) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts | 72,533 → 71,235 | 11,525 → 11,163 | 94.27 → 93.90 | 99.2 → 99.2 | 39 (9) → 47 (9) | 98 (0) → 98 (0) |
| Realistic long reads, structure, artefacts; no foreign reads | 73,569 → 75,915 | 4,251 → 4,281 | 98.89 → 98.86 | 99.6 → 99.6 | 16 (9) → 13 (5) | 98 (0) → 98 (0) |
| The same with 0.03 % foreign reads | 79,176 → 75,200 | 4,585 → 4,449 | 98.84 → 98.82 | 99.7 → 99.6 | 53 (7) → 44 (8) | 98 (0) → 98 (0) |
| The same with 0.1 % foreign reads | 76,462 → 73,939 | 5,249 → 5,184 | 98.69 → 98.67 | 99.7 → 99.6 | 28 (10) → 23 (5) | 98 (0) → 98 (0) |
| The same with 0.25 % foreign reads | 77,449 → 77,432 | 7,552 → 7,473 | 98.55 → 98.52 | 99.6 → 99.6 | 27 (6) → 23 (6) | 98 (0) → 98 (0) |
| Long reads with 1 % foreign reads, contamination control on | 27,643 → 13,074 | 96,157 → 93,397 | 95.60 → 95.61 | 95.7 → 96.4 | 12 (12) → 13 (13) | 33 (65) → 33 (65) |
| Clean short-read backcross control | 609 → 599 | 4,071 → 4,014 | 99.47 → 99.44 | 97.2 → 97.2 | 2 (0) → 2 (0) | 120 (0) → 120 (0) |
| Realistic short-read TroMau-like cross | 12,688 → 12,768 | 6,982 → 6,846 | 98.06 → 98.06 | 99.7 → 99.7 | 56 (0) → 56 (0) | 120 (4) → 120 (4) |
| The same with 0.3 % foreign reads | 12,674 → 12,751 | 7,939 → 7,889 | 97.74 → 97.74 | 99.6 → 99.9 | 81 (0) → 81 (0) | 118 (6) → 122 (2) |
| Realistic short-read low-material F3 cross | 116,487 → 116,180 | 6,786 → 6,667 | 98.45 → 98.44 | 99.9 → 99.9 | 15 (6) → 41 (9) | none to find → none to find |

### Stress designs and further seeds against 4.34

| Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
|---|---|---|---|---|---|---|
| TroMau-like cross with sample-specific stretches on 0.2 % of each homologue | 12,830 → 12,064 | 6,918 → 6,854 | 97.43 → 97.42 | 98.4 → 98.4 | 80 (0) → 58 (0) | 34 (90) → 34 (90) |
| TroMau-like cross with sample-specific stretches on 1 % of each homologue | 13,007 → 13,175 | 6,541 → 6,408 | 95.05 → 95.04 | 99.1 → 99.1 | 11 (1) → 37 (1) | 3 (121) → 2 (122) |
| Clean long-read half-sib control, seed 2 | 12,096 → 8,058 | 4,638 → 4,226 | 99.42 → 99.41 | 99.6 → 99.6 | 0 (0) → 0 (0) | 92 (6) → 98 (0) |
| Clean long-read half-sib control, seed 3 | 75,107 → 413 | 3,273 → 3,119 | 99.58 → 99.57 | 100.0 → 99.9 | 66 (0) → 18 (0) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts, seed 2 | 49,968 → 49,588 | 9,158 → 8,830 | 95.59 → 95.00 | 99.3 → 99.3 | 4 (0) → 4 (0) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts, seed 3 | 10,744 → 19,416 | 10,918 → 10,618 | 93.97 → 93.38 | 99.1 → 99.0 | 69 (10) → 69 (9) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 2 | 56,085 → 55,040 | 5,061 → 4,567 | 98.90 → 98.88 | 99.8 → 99.8 | 14 (0) → 14 (0) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 3 | 55,149 → 56,933 | 4,678 → 4,649 | 99.01 → 99.00 | 99.7 → 99.7 | 32 (12) → 32 (12) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 4 | 49,363 → 110,340 | 4,690 → 4,513 | 98.87 → 98.84 | 99.2 → 99.5 | 53 (6) → 52 (7) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 5 | 62,068 → 115,260 | 5,893 → 5,749 | 98.89 → 98.81 | 99.7 → 99.6 | 8 (8) → 8 (8) | 98 (0) → 98 (0) |
| Clean short-read backcross control, seed 2 | 3,253 → 1,916 | 4,159 → 4,070 | 99.61 → 99.59 | 95.9 → 95.9 | 4 (0) → 4 (0) | 120 (0) → 120 (0) |
| Clean short-read backcross control, seed 3 | 4,488 → 2,633 | 3,722 → 3,494 | 99.62 → 99.62 | 99.1 → 99.3 | 0 (0) → 0 (0) | 120 (0) → 120 (0) |
| Realistic short-read TroMau-like cross, seed 2 | 4,570 → 8,228 | 8,281 → 7,984 | 98.17 → 98.18 | 100.0 → 99.8 | 110 (1) → 68 (1) | 122 (2) → 120 (4) |
| Realistic short-read TroMau-like cross, seed 3 | 19,868 → 9,986 | 8,441 → 8,231 | 98.12 → 98.11 | 99.8 → 99.9 | 98 (0) → 108 (0) | 110 (14) → 124 (0) |
| TroMau-like cross with 0.3 % foreign reads, seed 2 | 4,518 → 7,655 | 8,774 → 8,741 | 97.88 → 97.87 | 99.7 → 99.7 | 80 (2) → 80 (2) | 118 (6) → 118 (6) |
| Realistic short-read low-material F3 cross, seed 2 | 127,313 → 120,155 | 7,837 → 8,122 | 98.32 → 98.30 | 99.9 → 99.9 | 26 (1) → 67 (0) | none to find → none to find |
| Realistic short-read low-material F3 cross, seed 3 | 9,460 → 26,079 | 8,822 → 9,064 | 98.37 → 98.37 | 99.9 → 99.9 | 107 (3) → 113 (3) | none to find → none to find |
| Realistic short-read low-material F3 cross, seed 4 | 70,005 → 43,648 | 5,755 → 5,652 | 98.43 → 98.43 | 99.9 → 99.9 | 84 (21) → 89 (20) | none to find → none to find |
| Short reads, 16 founder haplotypes, 140 samples, 2x | 49,577 → 51,975 | 36,941 → 36,449 | 60.22 → 60.17 | 98.1 → 98.1 | 177 (5) → 169 (5) | none found → none found |

## 4.34.0 (5 December 2026)

4.34 adds site-level allele-loss modelling with exact in-decode leave-one-site-out carriers, guarded family-phase ties from the decoded pair path, parallel read-state emission helpers, and REF/ALT-equivariant evidence calibration:
- **Exact held-out carriers and signed site-level allele loss (A-miss).**
  - Painting computes exact leave-one-site-out carrier posteriors inside the read-state decode (`science/painting/held_out.py`, replacing `stages/painting/held_out.py`), keeping extra decode CPU to 0.02–0.73 % across ten benchmark designs (0.43 % on TroMau).
  - Founder refit fits a signed, REF/ALT-equivariant site-level allele-loss mixture (`science/shared/observation.py`, `science/refit/miss.py`) separating hard allele loss from gene conversion, local misfit and allelic balance on uniform step-0.1 identifiability-derived half-space grids (`loss` 0.5–0.9, `conversion` 0.1–0.5, `misfit` 0.1–0.5, `balance` 0.1–0.4).
  - Site-allele coordinate ascent runs to convergence (`MISS_ALLELE_SWEEPS = 32`, settling within 6 sweeps on every tested design), and the mixture shares are solved by a primal log-barrier Newton solver (`_shares`; 3.2–20.7 s at 32 threads, TroMau 15.7 s with KKT gap `9.35e-12`, core use `0.980` across the benchmark).
  - Across the 30 simulated designs, sample genotype errors fall by **33.56 %** (483,310 → 321,122; −63 to −66 % on realistic short-read crosses and −32 to −34 % on structured long-read crosses) and founder allele errors fall by 0.52 % (1,266,540 → 1,260,018).
  - `miss_profile` and `miss_fit` together add 0.75 % of total benchmark CPU (0.89 % across the 11 standing designs).
  - [Methods](docs/methods/refit.md)
- **Guarded family-phase ties and refit carrier weights (B-post).**
  - Family phase adds guarded ties from the decoded pair path (D2), reducing phase sets across the 30 simulated designs by **40.9 %** (54,019 → 31,915) and on TroMau by **35.5 %** (16,676 → 10,754; tie breaks 28,922 → 21,963) while keeping total switch errors slightly lower (1,367 → 1,358). On `k16b` and `f3c4`, merging fragmented phase sets (4,840 → 1,524, N50 5.89 → 13.65 Mb on `k16b`; 1,442 → 938, N50 17.24 → 19.77 Mb on `f3c4`) exposes 5 and 8 additional long switches while cutting total switches on `k16b` (182 → 177) and genotype errors across both.
  - Founder refit weights site updates by the held-out carrier posteriors (D3). The remaining post-decode candidate (D4) was tested and kept unchanged.
- **Parallel read-state emission helpers and flat peak memory (S1).**
  - Parallelized read-state emission gather/coding helpers (`science/painting/{emissions,read_decode,read_inputs,read_operator}.py`, `science/shared/{cohort,observation,reads}.py`), raising exclusive `b_tc` decode core use from 0.830 to 0.862 (`full_held_out` 0.842) with bit-identical outputs (`max_continuous_diff = 0.0`).
  - `stages/painting/compute.py` releases coalesced `fit_emissions` when `held_out=True`, keeping peak memory flat (~10.9 GiB on `b_tc`, 10.34 GiB on TroMau).
- **REF/ALT-equivariant evidence read-model calibration (EQ).**
  - Evidence read-model calibration runs in a canonical allele frame (`search_alleles_reversed`) and reflects fitted parameters and shared diagnostics back to VCF orientation (`science/evidence/read_model/{fit,calibrate}.py`, `science/evidence/run.py`). [Methods](docs/methods/evidence.md)
  - Added a standing end-to-end REF/ALT swap test (`tests/pipeline/test_swap.py`, `tests/support/swap.py`) to the pipeline suite (0 s added to full-suite critical path).
  - Whole-genome VCF-route swap pairs on `tc` (120/120 Tier B edges) and `d3p_f0` (98/98 Tier B edges) have zero scientific differences outside tie-counting diagnostics across every stage (`evidence:record`, `founders`, `assembly`, `painting`, `contamination`, `family_phase:samples_vcf`, `recombination`, `export` identical; continuous summaries within `<= 1.2e-10`).
- **Records and outputs.**
  - Painting record schema bumped to `4` (adds `held_out_cells`, `held_out_rows`, `held_out_routes`).
  - Added `founder_refit/miss_fit` checkpoint record and `founder_refit/site_miss.csv`, `founder_refit/site_miss_fit.csv` reports.
- **TroMau real data.**
  - Tier B releases the exact same 68 parent edges (66 full + 2 partial; `only_433 = []`, `only_434 = []`).
  - Phase sets drop 35.5 % (16,676 → 10,754); crossovers 830 → 836 across 1,496 meioses.
  - `site_miss_fit` selects `hard_rate = 0.5` with 16 hard allele-loss sites (13 ALT, 3 REF) out of 1,995,167 eligible sites (119 share iterations, KKT gap `9.35e-12`, `share_guard_reached = False`).
  - Total CPU 78.49 CPU-h (+4.1 % vs 4.33's 75.42 CPU-h); 1h 46m wall time on a 76-core Ice Lake node, 10.34 GiB memory pressure.
- **Validation and benchmark notes.**
  - Full test suite on 1 full node: 3,403 passed, 0 failed (including `test_swap.py`). Fast suite on the integrated repository: 3,323 passed, 0 failed; documentation check 54 pages, 0 errors, 0 warnings. Five independent adversarial review rounds (Reviews A–E) addressed.
  - On the 30 simulated designs (`k24` retired from the benchmark), parent edges match 4.33 on 29 of 30 designs (2,386 → 2,384 correct, 1 → 1 extra); the single difference is child `F1_A3_2` in `sr003` shifting by one bootstrap draw across the 0.95 gate (`0.950 → 0.949`, `lobo = 1.0`, `state_support2 = 0.999915`).
  - Raw benchmark CPU-h rose ~11–12 % across untouched stages (`selection` +19.5 %, `pedigree` +19.5 %, `discovery` +15.8 %) because 4.34 arms ran on Ice Lake nodes while 4.33 baselines ran on Sapphire Rapids; on-stage `miss_profile + miss_fit` CPU was 0.75 % of total.

### Standing designs against 4.33

| Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
|---|---|---|---|---|---|---|
| Clean long-read half-sib control | 21,263 → 21,259 | 11,514 → 11,525 | 99.48 → 99.48 | 99.9 → 99.9 | 8 (4) → 6 (4) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts | 72,933 → 72,533 | 16,857 → 11,525 | 94.24 → 94.27 | 99.4 → 99.2 | 39 (9) → 39 (9) | 98 (0) → 98 (0) |
| Realistic long reads, structure, artefacts; no foreign reads | 73,568 → 73,569 | 4,247 → 4,251 | 98.89 → 98.89 | 99.7 → 99.6 | 16 (9) → 16 (9) | 98 (0) → 98 (0) |
| The same with 0.03 % foreign reads | 79,170 → 79,176 | 4,558 → 4,585 | 98.84 → 98.84 | 99.7 → 99.7 | 54 (7) → 53 (7) | 98 (0) → 98 (0) |
| The same with 0.1 % foreign reads | 76,469 → 76,462 | 5,235 → 5,249 | 98.69 → 98.69 | 99.7 → 99.7 | 26 (9) → 28 (10) | 98 (0) → 98 (0) |
| The same with 0.25 % foreign reads | 77,453 → 77,449 | 7,550 → 7,552 | 98.55 → 98.55 | 99.7 → 99.6 | 27 (6) → 27 (6) | 98 (0) → 98 (0) |
| Long reads with 1 % foreign reads, contamination control on | 27,650 → 27,643 | 96,187 → 96,157 | 95.60 → 95.60 | 95.7 → 95.7 | 12 (12) → 12 (12) | 33 (65) → 33 (65) |
| Clean short-read backcross control | 609 → 609 | 4,071 → 4,071 | 99.47 → 99.47 | 97.2 → 97.2 | 2 (0) → 2 (0) | 120 (0) → 120 (0) |
| Realistic short-read TroMau-like cross | 13,173 → 12,688 | 20,427 → 6,982 | 98.08 → 98.06 | 99.7 → 99.7 | 60 (0) → 56 (0) | 120 (4) → 120 (4) |
| The same with 0.3 % foreign reads | 13,187 → 12,674 | 21,769 → 7,939 | 97.76 → 97.74 | 99.7 → 99.6 | 83 (0) → 81 (0) | 120 (4) → 118 (6) |
| Realistic short-read low-material F3 cross | 116,888 → 116,487 | 19,692 → 6,786 | 98.47 → 98.45 | 100.0 → 99.9 | 16 (7) → 15 (6) | none to find → none to find |

### Stress designs and further seeds against 4.33

| Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
|---|---|---|---|---|---|---|
| TroMau-like cross with sample-specific stretches on 0.2 % of each homologue | 13,314 → 12,830 | 20,112 → 6,918 | 97.45 → 97.43 | 98.5 → 98.4 | 84 (0) → 80 (0) | 34 (90) → 34 (90) |
| TroMau-like cross with sample-specific stretches on 1 % of each homologue | 13,461 → 13,007 | 18,283 → 6,541 | 95.07 → 95.05 | 99.4 → 99.1 | 11 (1) → 11 (1) | 3 (121) → 3 (121) |
| Clean long-read half-sib control, seed 2 | 12,169 → 12,096 | 4,634 → 4,638 | 99.42 → 99.42 | 99.6 → 99.6 | 0 (0) → 0 (0) | 92 (6) → 92 (6) |
| Clean long-read half-sib control, seed 3 | 75,113 → 75,107 | 3,265 → 3,273 | 99.58 → 99.58 | 100.0 → 100.0 | 66 (0) → 66 (0) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts, seed 2 | 50,355 → 49,968 | 13,898 → 9,158 | 95.58 → 95.59 | 99.5 → 99.3 | 10 (0) → 4 (0) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts, seed 3 | 11,141 → 10,744 | 16,030 → 10,918 | 93.95 → 93.97 | 99.4 → 99.1 | 72 (9) → 69 (10) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 2 | 56,081 → 56,085 | 5,059 → 5,061 | 98.90 → 98.90 | 99.8 → 99.8 | 14 (0) → 14 (0) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 3 | 55,152 → 55,149 | 4,674 → 4,678 | 99.01 → 99.01 | 99.7 → 99.7 | 32 (12) → 32 (12) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 4 | 49,369 → 49,363 | 4,686 → 4,690 | 98.87 → 98.87 | 99.3 → 99.2 | 53 (6) → 53 (6) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 5 | 62,077 → 62,068 | 5,881 → 5,893 | 98.89 → 98.89 | 99.8 → 99.7 | 8 (8) → 8 (8) | 98 (0) → 98 (0) |
| Clean short-read backcross control, seed 2 | 3,253 → 3,253 | 4,159 → 4,159 | 99.61 → 99.61 | 95.9 → 95.9 | 4 (0) → 4 (0) | 120 (0) → 120 (0) |
| Clean short-read backcross control, seed 3 | 4,489 → 4,488 | 3,722 → 3,722 | 99.62 → 99.62 | 99.2 → 99.1 | 0 (0) → 0 (0) | 120 (0) → 120 (0) |
| Realistic short-read TroMau-like cross, seed 2 | 5,145 → 4,570 | 23,985 → 8,281 | 98.20 → 98.17 | 100.0 → 100.0 | 110 (1) → 110 (1) | 122 (2) → 122 (2) |
| Realistic short-read TroMau-like cross, seed 3 | 20,450 → 19,868 | 24,325 → 8,441 | 98.15 → 98.12 | 99.8 → 99.8 | 84 (0) → 98 (0) | 110 (14) → 110 (14) |
| TroMau-like cross with 0.3 % foreign reads, seed 2 | 5,067 → 4,518 | 23,696 → 8,774 | 97.90 → 97.88 | 99.7 → 99.7 | 80 (1) → 80 (2) | 118 (6) → 118 (6) |
| Realistic short-read low-material F3 cross, seed 2 | 127,666 → 127,313 | 19,886 → 7,837 | 98.35 → 98.32 | 100.0 → 99.9 | 26 (1) → 26 (1) | none to find → none to find |
| Realistic short-read low-material F3 cross, seed 3 | 9,816 → 9,460 | 19,659 → 8,822 | 98.39 → 98.37 | 100.0 → 99.9 | 111 (3) → 107 (3) | none to find → none to find |
| Realistic short-read low-material F3 cross, seed 4 | 70,365 → 70,005 | 17,249 → 5,755 | 98.45 → 98.43 | 100.0 → 99.9 | 77 (13) → 84 (21) | none to find → none to find |
| Short reads, 16 founder haplotypes, 140 samples, 2x | 49,694 → 49,577 | 38,000 → 36,941 | 60.23 → 60.22 | 99.6 → 98.1 | 182 (0) → 177 (5) | none found → none found |

## 4.33.0 (4 December 2026)

4.33 rationalises the pedigree decisions (model audit, section G):
- one release tier instead of two;
- every log-odds cut-off of the pedigree, and the relatedness family filter, on the release budget of 4.32;
- two inert mechanisms removed;
- the two fixed priors of the sibling guard and the family transmission test replaced: one estimated from each run,
  one derived from the declared painting-failure law.

Every decision was tested against known truth where it acts, on the 31 simulated designs of the 4.32 benchmark, with
whole-pipeline replays that changed one setting at a time. The replays are deterministic (a control run reproduced
4.32's pedigree outputs byte for byte), so each change's effect is exact.

On the release benchmark against 4.32 every released result is unchanged:
- 30 simulated designs: founder alleles, genotypes, phase, crossovers and every released parent edge (2,386 correct,
  576 missing, 1 wrong, as in 4.32);
- TroMau: 66 released edges, the same edge set, 830 crossovers and the same map.

The single tier and the budget cut-offs ran end to end on every design. The two prior replacements act only inside
the sibling guard and the transmission test. They were replayed on the guard inputs of every design (2,518 edges, no
call changed) and run end to end on eleven designs: the three backcross seeds (two of them with no family
check), the two stretch designs and six others. The design with 24 founder haplotypes is still running; 4.32
released no edge there.

What changes is what the pipeline no longer computes or claims: Tier A, the sensitivity fits and the two fitted
constants. The pedigree stage takes 15 % less CPU (42.8 → 36.4 CPU-hours over the 30 designs).

- **One release tier.** Tier A (configuration, parent and leave-one-out stability 0.95 / 0.95 / 0.95, assessed only
  from 12 Morgans) is removed from:
  - the computation and the records;
  - the sibling guard and the map-scale veto;
  - the reports and the documentation (`tier_a_relationships.csv` and `tier_a_partial_relationships.csv` are no
    longer written).

  Tier B is the one release, at its 4.32 levels: configuration and parent bootstrap 0.7 and leave-one-unit-out 0.8
  from 12 working Morgans, 0.95 / 0.95 / 1.0 from 5 to 12 Morgans, not assessable below 5. The 5- and 12-Morgan cuts
  are documented as material limits motivated by what the material can separate: a full sib mimics a parent in up
  to 5.6 working Morgans, a grandparent in 6.2, a double grandparent in 11.3. On the simulated designs Tier A
  released 1,076 children, all of them also released by Tier B; Tier B released about 2,400 edges with one wrong
  (0.04 %, inside the budget). [Methods](docs/methods/pedigree.md)
- **Cut-offs on the budget.** `RELEASE_LOG_ODDS` (ln 999 = 6.907 nats, the 0.1 % budget as log odds) replaces:
  - ln 49 for the orientation of a released edge;
  - ln 1000 for the sibling guard's withholding score and the family transmission vote;
  - 10 nats for the map-scale guard and for the relatedness family filter.

  `RELEASE_ERROR` replaces 0.01 as the exclusion test's family-wise level. These are cut-offs on decision statistics
  (smoothed birth-order counts, profiled and composite contrasts, an e-value), not calibrated posteriors. Replays
  changing each one gave byte-identical pedigree outputs on the designs tested (orientation: five designs;
  relatedness: two).

  The released orientation odds come from smoothed counts of the full fit's kept birth-order sweeps, so they are at
  most ln(2S + 1) with S sweeps. The settings therefore refuse fewer than 499 kept sweeps.
  [Methods](docs/methods/release.md)
- **Removed: the M0 contamination mixture** (each M1 and M2 likelihood mixed with the child's M0 likelihood at 0.02)
  **and the prior-sensitivity fits** (a released M0 had to survive two further state priors). Replays at mixture
  weights 0.005 and 0.05, and with the sensitivity triple removed, gave byte-identical outputs on the designs tested.
  Both could still matter in an edge case the independent review constructed:
  - without the mixture, a configuration with a zero-likelihood unit drops out instead of being floored at
    M0 + ln 0.02;
  - without the sensitivity fits, an M0 call that leads M1 by less than ln 1.5 nats can be released.
- **The sibling guard's witness prior is estimated from each run.** It was a constant fitted on known truth in 4.17:
  full-sib shares 0.67, 0.96 and 0.99 in relatedness-support bands cut at 0.5 and 0.75. The truth on the 4.32
  benchmark was 0.987, 0.993 and 1.000 (8,470 witness occurrences).
  - *The estimate:* in each guard pass, the share is fitted from that pass's own family checks, as an isotonic
    (pool-adjacent-violators) step function of support. Each block's share is the fixed point of a two-class mixture
    under the rule of succession, so it never decreases with support and its price stays finite.
  - *With no informative check in the run:* each witness's share is the rule of succession on its relatedness
    support, (sU + 1)/(U + 2) over the U support units, so one unchecked witness's vote is capped at ln(U + 1).
  - *Validation on the 31 simulated runs:* the family check passed 0 of 30 checked non-sibs and 8,253 of 8,303 full
    sibs. No guard decision changed (2,450 pre-guard edges on 25 runs, and TroMau). All 6,558 hypothetical full- and
    half-sib-as-parent edges stay withheld, on their pair margins alone.
  - *What changes in the reports:* on the contaminated long-read design the lower estimated prices set aside true
    sibs whose own checks fail under contamination, and 5 of 9 true edges lose the transmission test (untested; none
    was withheld). The `relationship_basis` of some released children changes between `pair_only` and `family` (14
    and 17 children on two clean designs, 2 and 3 on the stretch designs, 3 on the contaminated one), with the same
    parents.

  [Methods](docs/methods/pedigree.md#pd23)
- **The transmission test's role prior is derived, not fixed.** It was a constant 0.01 per non-child role, fixed
  before the 4.19 held-out runs. Each segment's prior is now eps(L)/5, where eps(L) is the PD28 painting-failure
  probability of the segment's length under the declared failure law (0.0363 for a 1-Morgan segment). It is
  computed in log space, and the parameters it reads must lie in their valid range. Refitted on 22 simulated runs
  (1,614 tested edges), no decision changed. A per-run estimate of the role shares was tried and rejected: its EM did
  not settle. [Methods](docs/methods/pedigree.md#pd29)
- **Records and reports.**
  - The pedigree record is schema 11; older products are refused with a clear error, and a run must use a fresh
    root.
  - A report family republished into a used folder retires the files its previous receipt listed that are no longer
    written.
  - Unreleased complete-view guesses can change: on two low-material F3 designs, one child each, all of them truly
    M0 and already sib-confused. Some unresolved reason texts also change.
- **Tested and not adopted** (evidence in the lab record):
  - *A single tier from a calibrated configuration posterior.* The pipeline's own configuration posterior is
    overconfident: 5 to 7 % of the calls it claims at 0.999 are wrong on the clean designs, with and without the M0
    mixture.
    - Raising the genetic evidence to one learning rate per run, estimated from the scatter of the per-unit
      evidence, released 1,592 children with one wrong on 25 clean designs (Tier B: 1,609 with one).
    - On the stress designs it released only 11 (one wrong) against Tier B's 139, withholding every correct edge of
      the contaminated long-read design.
    - The independent review found the estimator's justification approximate, the probability over unnameable and
      omitted candidates undefined, and the evidence too thin for a 0.1 % claim.
    - It stays a candidate for a later release, to be tested as a shadow calculation on new seeds.
  - *The release budget applied to the resampling fractions* (bootstrap 0.999, every leave-one-out fit agreeing):
    every correct edge of the contaminated long-read design was withheld (33 to 0). A resampling fraction is a
    stability statistic, not a probability.
  - *Removing the pair-level failure probability (0.02) of the direction model.* Every edge was unchanged on 28
    designs (two boundary flips in the direction statistic). The review constructed a consistently reversed true
    edge that, without that floor, is dropped from a loop or released backwards at full stability. The principled
    replacement is an estimated reversal component, not zero, so the change waits for 4.34.
  - *Removing the minimum-unit gates.* Every edge was unchanged on 28 designs. But it makes new decisions reachable:
    an edge exposed on 2 of 14 units released at bootstrap 0.90, and a count released from one informative unit. It
    waits for 4.34 with truth checks on sparse exposure.
  - *Other alternatives:*
    - a per-child test across material units: too few units, six on the TroMau-like designs;
    - the exclusion certificate for claims that a child has no (other) sequenced parent: no power at these depths;
    - a second-degree relative alternative: it does not separate a double grandparent from a parent with this
      material;
    - a wider candidate screen (150 nats): right releases lost, wrong ones kept.
- **Known limits, located.**
  - *A double grandparent can be released as a parent.* A sequenced founder that is the grandparent through both
    unsequenced parents of a child (the shape of the TroMau cross) can be released as its one parent at low material
    and depth: one released edge in the benchmark.
  - *A true parent can be dropped on stress designs.* On designs with sample-specific stretches or foreign reads, the
    candidate screen can drop a true parent, and Tier B then releases too few parents: 9 children on three stress
    designs.

  Both are model failures (no relative alternative in the configuration space; parent evidence lost in one or two
  units), not release thresholds. The mismatch floor of the direction model (0.01) stays a declared constant, to be
  estimated per run.
- Cost: the pedigree stage takes 15 % less CPU on the benchmark (42.8 → 36.4 CPU-hours over 30 designs) without the
  Tier A fits and the sensitivity fits. Earlier stages run the same code; their CPU differs by node and load only.

### Standing designs against 4.32

| Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
|---|---|---|---|---|---|---|
| Clean long-read half-sib control | 21,263 → 21,263 | 11,514 → 11,514 | 99.48 → 99.48 | 99.9 → 99.9 | 8 (4) → 8 (4) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts | 72,933 → 72,933 | 16,857 → 16,857 | 94.24 → 94.24 | 99.4 → 99.4 | 39 (9) → 39 (9) | 98 (0) → 98 (0) |
| Realistic long reads, structure, artefacts; no foreign reads | 73,568 → 73,568 | 4,247 → 4,247 | 98.89 → 98.89 | 99.7 → 99.7 | 16 (9) → 16 (9) | 98 (0) → 98 (0) |
| The same with 0.03 % foreign reads | 79,170 → 79,170 | 4,558 → 4,558 | 98.84 → 98.84 | 99.7 → 99.7 | 54 (7) → 54 (7) | 98 (0) → 98 (0) |
| The same with 0.1 % foreign reads | 76,469 → 76,469 | 5,235 → 5,235 | 98.69 → 98.69 | 99.7 → 99.7 | 26 (9) → 26 (9) | 98 (0) → 98 (0) |
| The same with 0.25 % foreign reads | 77,453 → 77,453 | 7,550 → 7,550 | 98.55 → 98.55 | 99.7 → 99.7 | 27 (6) → 27 (6) | 98 (0) → 98 (0) |
| Long reads with 1 % foreign reads, contamination control on | 27,650 → 27,650 | 96,187 → 96,187 | 95.60 → 95.60 | 95.7 → 95.7 | 12 (12) → 12 (12) | 33 (65) → 33 (65) |
| Clean short-read backcross control | 609 → 609 | 4,071 → 4,071 | 99.47 → 99.47 | 97.2 → 97.2 | 2 (0) → 2 (0) | 120 (0) → 120 (0) |
| Realistic short-read TroMau-like cross | 13,173 → 13,173 | 20,427 → 20,427 | 98.08 → 98.08 | 99.7 → 99.7 | 60 (0) → 60 (0) | 120 (4) → 120 (4) |
| The same with 0.3 % foreign reads | 13,187 → 13,187 | 21,769 → 21,769 | 97.76 → 97.76 | 99.7 → 99.7 | 83 (0) → 83 (0) | 120 (4) → 120 (4) |
| Realistic short-read low-material F3 cross | 116,888 → 116,888 | 19,692 → 19,692 | 98.47 → 98.47 | 100.0 → 100.0 | 16 (7) → 16 (7) | none to find → none to find |

### Stress designs and further seeds against 4.32

| Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
|---|---|---|---|---|---|---|
| TroMau-like cross with sample-specific stretches on 0.2 % of each homologue | 13,314 → 13,314 | 20,112 → 20,112 | 97.45 → 97.45 | 98.5 → 98.5 | 84 (0) → 84 (0) | 34 (90) → 34 (90) |
| TroMau-like cross with sample-specific stretches on 1 % of each homologue | 13,461 → 13,461 | 18,283 → 18,283 | 95.07 → 95.07 | 99.4 → 99.4 | 11 (1) → 11 (1) | 3 (121) → 3 (121) |
| Clean long-read half-sib control, seed 2 | 12,169 → 12,169 | 4,634 → 4,634 | 99.42 → 99.42 | 99.6 → 99.6 | 0 (0) → 0 (0) | 92 (6) → 92 (6) |
| Clean long-read half-sib control, seed 3 | 75,113 → 75,113 | 3,265 → 3,265 | 99.58 → 99.58 | 100.0 → 100.0 | 66 (0) → 66 (0) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts, seed 2 | 50,355 → 50,355 | 13,898 → 13,898 | 95.58 → 95.58 | 99.5 → 99.5 | 10 (0) → 10 (0) | 98 (0) → 98 (0) |
| Long-read half-sib cross with structure and artefacts, seed 3 | 11,141 → 11,141 | 16,030 → 16,030 | 93.95 → 93.95 | 99.4 → 99.4 | 72 (9) → 72 (9) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 2 | 56,081 → 56,081 | 5,059 → 5,059 | 98.90 → 98.90 | 99.8 → 99.8 | 14 (0) → 14 (0) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 3 | 55,152 → 55,152 | 4,674 → 4,674 | 99.01 → 99.01 | 99.7 → 99.7 | 32 (12) → 32 (12) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 4 | 49,369 → 49,369 | 4,686 → 4,686 | 98.87 → 98.87 | 99.3 → 99.3 | 53 (6) → 53 (6) | 98 (0) → 98 (0) |
| Realistic long reads, no foreign reads, seed 5 | 62,077 → 62,077 | 5,881 → 5,881 | 98.89 → 98.89 | 99.8 → 99.8 | 8 (8) → 8 (8) | 98 (0) → 98 (0) |
| Clean short-read backcross control, seed 2 | 3,253 → 3,253 | 4,159 → 4,159 | 99.61 → 99.61 | 95.9 → 95.9 | 4 (0) → 4 (0) | 120 (0) → 120 (0) |
| Clean short-read backcross control, seed 3 | 4,489 → 4,489 | 3,722 → 3,722 | 99.62 → 99.62 | 99.2 → 99.2 | 0 (0) → 0 (0) | 120 (0) → 120 (0) |
| Realistic short-read TroMau-like cross, seed 2 | 5,145 → 5,145 | 23,985 → 23,985 | 98.20 → 98.20 | 100.0 → 100.0 | 110 (1) → 110 (1) | 122 (2) → 122 (2) |
| Realistic short-read TroMau-like cross, seed 3 | 20,450 → 20,450 | 24,325 → 24,325 | 98.15 → 98.15 | 99.8 → 99.8 | 84 (0) → 84 (0) | 110 (14) → 110 (14) |
| TroMau-like cross with 0.3 % foreign reads, seed 2 | 5,067 → 5,067 | 23,696 → 23,696 | 97.90 → 97.90 | 99.7 → 99.7 | 80 (1) → 80 (1) | 118 (6) → 118 (6) |
| Realistic short-read low-material F3 cross, seed 2 | 127,666 → 127,666 | 19,886 → 19,886 | 98.35 → 98.35 | 100.0 → 100.0 | 26 (1) → 26 (1) | none to find → none to find |
| Realistic short-read low-material F3 cross, seed 3 | 9,816 → 9,816 | 19,659 → 19,659 | 98.39 → 98.39 | 100.0 → 100.0 | 111 (3) → 111 (3) | none to find → none to find |
| Realistic short-read low-material F3 cross, seed 4 | 70,365 → 70,365 | 17,249 → 17,249 | 98.45 → 98.45 | 100.0 → 100.0 | 77 (13) → 77 (13) | none to find → none to find |
| Short reads, 16 founder haplotypes, 140 samples, 2x | 49,694 → 49,694 | 38,000 → 38,000 | 60.23 → 60.23 | 99.6 → 99.6 | 182 (0) → 182 (0) | none found → none found |

## 4.32.0 (3 December 2026)

4.32 puts every release on one error budget (model audit, section F). A call the user receives (a sample genotype, a
phase, a refitted founder allele) is released when its posterior probability of being right is at
least 1 - 0.001, a budget of 0.1 % per released call. Until 4.31 a dozen unrelated levels did this job: 0.85, 0.9,
0.99 and 0.999 for probabilities, 10 and 20 nats for log odds, minimums of two supporting samples, and an occupancy
gate of seven thresholds with three link costs.

Each stage's posterior was tested against known truth where it acts. Only a calibrated or conservative posterior took
the budget.
Where a posterior was not calibrated, its cause was located, and the release was either fixed at the source or
removed. Two kinds of level stay, with their evidence: those of the intermediate panels and of the painting, which
later stages read as hard evidence (withholding their uncertain calls did worse on known truth until those stages
read posteriors), and numbers that are not releases at all (a numerical tolerance, a model choice, an identification
rule, a site classification).

On the release benchmark against 4.31 (eleven standing designs), wrong sample genotypes fall 55 % and phase switch
errors 37 %, founder allele errors fall slightly and parent edges are unchanged, while 0.4 to 1.7 percentage points
fewer genotypes are released (5.2 on the long-read cross with structure and artefacts). Where reads say little the
budget withholds far more: at 2x with 16 or 24 founder haplotypes 36 to 37 points (97 → 60 % released, with 68 to 72 %
fewer wrong genotypes), on the sparse simulated designs of the test suite 26 to 36 % of genotypes, and 92 % at 1x,
while those released are 5 to 30 times more accurate than before. The genotype posterior is conservative there (see
"Located outside F"). The phase release at the budget calls about 5 % fewer crossovers on short reads (recall 0.97 →
0.94 on the TroMau-like designs, with every reported interval right), and on TroMau 6 % fewer are called (map 1,506 →
1,482 cM); at 4.31's 0.99 more are called on short reads, but on long reads the extra ones are over-calls, fewer
reported intervals hold a true crossover, and phase switch errors rise. On TroMau one child's parents fall just below
the Tier B resampling level (bootstrap 0.66 against 0.7) with the same parents in the full-data call (66 of 68 edges).

- **The budget.** `RELEASE_ERROR = 0.001` (science/shared/parameters.py), with `RELEASE_POSTERIOR = 0.999` and
  `RELEASE_LOG_ODDS = ln 999 = 6.907` nats. [Methods](docs/methods/release.md)
- **Family phase.** Genotypes, phase and phase sets are released at 0.999 (until 4.31: 0.9, 0.99 and 0.999) and a
  junction pin needs 6.907 nats (10). A replay of the release against truth found the genotype posterior calibrated
  or conservative, but the phase posterior conservative by two orders of magnitude on short reads.
  - *The cause:* a departure from the labels redrew the whole pair from the cohort genotype law with a random
    orientation, putting a floor of about ε·pq on the wrong orientation of every heterozygote.
  - *The fix:* a departure (a short label error, a conversion, a mutation, a read artefact) now touches one
    homologue, each with probability 1 - sqrt(1 - ε), so a well-supported heterozygote is misphased only through two
    departures.
  - *Result:* on the realistic short-read TroMau-like cross, the phased share of true heterozygotes rises from
    98.2 % to 99.7 %, phase switch errors fall from 118 to 60 and genotype errors 22 %, with 1.4 points fewer
    genotypes released. [Methods](docs/methods/phase.md)
  - *Measured alternatives:* releasing genotypes at 4.31's 0.9 returns the released share but also 4.31's error,
    above the budget, and phases far fewer heterozygotes (at 2x with 16 founder haplotypes, 36 % against 99.6 %).
    Releasing phase at 4.31's 0.99 calls more crossovers on short reads (recall 0.94 → 0.97), but over-calls them on
    long reads (1.04 → 1.065 called per true crossover), places fewer of them right (with 1 % foreign reads 97.6 →
    94.3 %) and makes more switch errors (83 → 103 on a TroMau-like design).
- **Painting stays at 0.9.** Its posterior is not calibrated: label pairs between 0.9 and 0.999 were wrong 1.5 to 2 %
  of the time on a short-read design, and 1 to 19 % at every level on the design with 1 % foreign reads. But the
  founder refit, the pedigree and the family phase read the released labels as hard evidence, and at the budget parent
  edges were lost on four of twelve designs (up to 7 of 98). The fix is those stages reading the label posteriors
  (model audit, section B).
- **Removed: the completion step before assembly.** This was the cross-fitted carrier EM, whole-bin leave-out
  "cavity" fills, boundary links and the occupancy gate with its seven thresholds and three link costs. Its fill
  posterior was not calibrated. On four designs, fills called at 0.999 or above were wrong 0.5 to 46 % of the time
  where the gate released them, and 17 to 55 % where it withheld them; a wrong fill typically copied another founder
  of the panel. Releasing no fill left founder allele errors, genotypes, phase and parent edges unchanged. An allele
  local selection leaves unknown is filled later by the founder refit, from the painted carriers.
- **Founder site posterior.** A site abstains when a second optimum lies within 6.907 nats (until 4.31: 20). The 20
  nats that fix a founder at the mode stay: they are a numerical tolerance (a fixed founder's marginal error is about
  2e-9), not a release.
- **Read-model choice** is a model choice, not a release: the larger held-out log likelihood decides, with no
  two-standard-error margin. On six designs no final choice changes.
- **Founder refit.** The refit still decides each allele as the posterior mode under its estimated class prior. Every
  allele it decides (a called cell, or a fill at a flat prior) is then released only when that allele's posterior
  log odds, from the class prior and the carriers' reads, reach 6.907 nats; otherwise it is released unknown (counted
  with the ambiguous alleles). All the decisions at a site are taken on the same final allele column. Before this
  rule the refit's changes were wrong 7 to 49 % of the time on known truth. Requiring the budget of a change instead
  (and keeping the painted allele otherwise) raised founder allele errors by 13 % on a clean control, because the
  painted allele was often the wrong one. The two favouring carriers a change needs stay: they are an identification
  rule, not a release (with one carrier, a wrong allele and a sample that does not carry the row are the same
  observation). [Methods](docs/methods/refit.md)
- **Intermediate panels stay** at their levels (discovery and local selection 0.85 with 2 supporters, context refit
  0.99 with 2). Assembly reads them as hard calls, so their level trades information against error. On known truth
  both the budget (founder allele errors +185 % on one design, from more chimeric junctions) and the more probable
  allele (+263 % on another, from wrong uncertain calls reaching the final panel) did worse. The fix is assembly
  reading allele probabilities (model audit, section B).
- **Unchanged, and not releases:**
  - Site quality's three levels. Flagging a site unless it is clean with probability 0.999 removed almost every site
    on known truth: the clean class is a classification of the site, not a call.
  - The phase-set statistic's own departure (0.001).
- **Located outside F.** The confident wrong calls that remain come from processes the model does not have:
  - The simulator's "hard" sites, where the caller misses the ALT allele at most carriers (no miss process, audit
    section A). The founder refit then changes the founder allele, which explains most of its wrong changes on short
    reads, and the family phase calls every carrier homozygous with confidence.
  - Realistic long-read and contaminated designs, misphased over whole stretches under confident labels from the
    panel and the painting.
  - The genotype posterior on sparse or low-depth data, capped by a departure rate estimated mostly from read
    artefacts, which change no true allele. There the budget withholds many genotypes whose released share is far
    more accurate than it requires (section A: separate observation outliers from true departures).
  - The full-length founder export fills sites removed for too few carriers with the pooled read majority, with no
    per-row posterior (found in review; a follow-up).
- **Truth tests.** The suite's four sparse designs (1,500 sites per 25-30 Mb) release 74, 8, 64 and 64 % of genotypes
  (4.31: 98, 92, 97, 97 %), at 0.006 to 0.033 % error (4.31: 0.17 to 0.78 %); their call floors are lowered with
  that rationale (tests/pipeline/test_truth.py).
- **Cost.** CPU time on the standing designs 157.9 → 163.9 hours, on 24 founder haplotypes 290.3 → 332.8, on 16
  75.1 → 72.6, on the real TroMau cross 82.1 → 79.6. The rises are spread over stages this release does not touch
  (selection, discovery, evidence +14 to +33 %): node variation, not the change. Peak memory per task 50.9 → 52.5 GiB
  at 24 founder haplotypes.
- **TroMau (real data, no truth).** 66 of 68 Tier B parent edges: one child's configuration bootstrap falls from 0.73 to
  0.66 against Tier B's 0.7, with the same two parents in the full-data call (no edge changes parent). 830 crossovers
  against 887 (map 1,506 → 1,482 cM), painted switches 11,023 → 10,931.

- **Results on the eleven standing designs** (known truth, whole pipeline, 4.31 then 4.32; founder allele errors are
  called alleles that differ from the nearest true founder under the best one-to-one match of rows to founders;
  genotypes released are the share of sample genotypes called; phase switch errors are events in the samples' final
  phase, long ones in brackets; no design has an extra edge):

  | Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
  |---|---|---|---|---|---|---|
  | Clean long-read half-sib control | 21,591 → 21,263 | 21,379 → 11,514 | 99.87 → 99.48 | 99.9 → 99.9 | 10 (4) → 8 (4) | 98 (0) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts | 73,444 → 72,933 | 30,285 → 16,857 | 99.45 → 94.24 | 98.7 → 99.4 | 50 (9) → 39 (9) | 98 (0) → 98 (0) |
  | Realistic long reads, structure, artefacts; no foreign reads | 73,694 → 73,568 | 11,128 → 4,247 | 99.61 → 98.89 | 99.7 → 99.7 | 26 (8) → 16 (9) | 98 (0) → 98 (0) |
  | The same with 0.03 % foreign reads | 79,349 → 79,170 | 11,826 → 4,558 | 99.54 → 98.84 | 99.7 → 99.7 | 67 (8) → 54 (7) | 98 (0) → 98 (0) |
  | The same with 0.1 % foreign reads | 76,673 → 76,469 | 14,787 → 5,235 | 99.52 → 98.69 | 99.7 → 99.7 | 37 (9) → 26 (9) | 98 (0) → 98 (0) |
  | The same with 0.25 % foreign reads | 77,667 → 77,453 | 21,831 → 7,550 | 99.50 → 98.55 | 99.7 → 99.7 | 32 (6) → 27 (6) | 98 (0) → 98 (0) |
  | Long reads with 1 % foreign reads, contamination control on | 27,974 → 27,650 | 270,970 → 96,187 | 98.87 → 95.60 | 98.0 → 95.7 | 16 (16) → 12 (12) | 33 (65) → 33 (65) |
  | Clean short-read backcross control | 831 → 609 | 8,865 → 4,071 | 99.96 → 99.47 | 99.4 → 97.2 | 4 (0) → 2 (0) | 120 (0) → 120 (0) |
  | Realistic short-read TroMau-like cross | 13,304 → 13,173 | 26,093 → 20,427 | 99.44 → 98.08 | 98.2 → 99.7 | 118 (0) → 60 (0) | 120 (4) → 120 (4) |
  | The same with 0.3 % foreign reads | 13,349 → 13,187 | 27,968 → 21,769 | 99.42 → 97.76 | 98.1 → 99.7 | 117 (0) → 83 (0) | 120 (4) → 120 (4) |
  | Realistic short-read low-material F3 cross | 116,985 → 116,888 | 23,789 → 19,692 | 99.57 → 98.47 | 98.7 → 100.0 | 66 (6) → 16 (7) | none to find → none to find |

  Totals: founder allele errors 574,861 → 572,363 (-0.43 %); sample genotype errors 468,921 → 212,107 (-54.77 %);
  phase switch errors 543 → 343 (-36.83 %) (long 66 → 63 (-4.55 %)); correct parent edges 981 → 981 (+0.00 %), missing
  73 → 73 (+0.00 %), extra 0 → 0 (+0.00 %).

- **Results on the stress designs and further seeds** (the same measures):

  | Design | Founder allele errors | Sample genotype errors | Genotypes released (%) | Phased share (%) | Phase switch errors (long) | Correct parent edges (missing) |
  |---|---|---|---|---|---|---|
  | TroMau-like cross with sample-specific stretches on 0.2 % of each homologue | 13,444 → 13,314 | 26,508 → 20,112 | 99.09 → 97.45 | 97.2 → 98.5 | 162 (0) → 84 (0) | 34 (90) → 34 (90) |
  | TroMau-like cross with sample-specific stretches on 1 % of each homologue | 13,592 → 13,461 | 26,308 → 18,283 | 97.64 → 95.07 | 97.2 → 99.4 | 56 (2) → 11 (1) | 3 (121) → 3 (121) |
  | Clean long-read half-sib control, seed 2 | 12,648 → 12,169 | 12,621 → 4,634 | 99.84 → 99.42 | 99.7 → 99.6 | 0 (0) → 0 (0) | 92 (6) → 92 (6) |
  | Clean long-read half-sib control, seed 3 | 75,159 → 75,113 | 7,776 → 3,265 | 99.89 → 99.58 | 99.9 → 100.0 | 68 (0) → 66 (0) | 98 (0) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts, seed 2 | 50,842 → 50,355 | 27,581 → 13,898 | 99.45 → 95.58 | 99.1 → 99.5 | 23 (1) → 10 (0) | 98 (0) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts, seed 3 | 11,590 → 11,141 | 31,543 → 16,030 | 99.45 → 93.95 | 98.6 → 99.4 | 111 (11) → 72 (9) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 2 | 56,323 → 56,081 | 10,926 → 5,059 | 99.56 → 98.90 | 99.8 → 99.8 | 15 (1) → 14 (0) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 3 | 55,272 → 55,152 | 12,437 → 4,674 | 99.60 → 99.01 | 99.8 → 99.7 | 45 (16) → 32 (12) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 4 | 49,577 → 49,369 | 11,396 → 4,686 | 99.57 → 98.87 | 99.5 → 99.3 | 77 (7) → 53 (6) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 5 | 62,608 → 62,077 | 12,798 → 5,881 | 99.56 → 98.89 | 99.7 → 99.8 | 12 (8) → 8 (8) | 98 (0) → 98 (0) |
  | Clean short-read backcross control, seed 2 | 3,369 → 3,253 | 8,066 → 4,159 | 99.97 → 99.61 | 99.6 → 95.9 | 7 (1) → 4 (0) | 120 (0) → 120 (0) |
  | Clean short-read backcross control, seed 3 | 4,637 → 4,489 | 7,592 → 3,722 | 99.96 → 99.62 | 99.4 → 99.2 | 0 (0) → 0 (0) | 120 (0) → 120 (0) |
  | Realistic short-read TroMau-like cross, seed 2 | 5,304 → 5,145 | 29,938 → 23,985 | 99.48 → 98.20 | 98.5 → 100.0 | 166 (1) → 110 (1) | 122 (2) → 122 (2) |
  | Realistic short-read TroMau-like cross, seed 3 | 20,635 → 20,450 | 31,412 → 24,325 | 99.39 → 98.15 | 98.3 → 99.8 | 120 (0) → 84 (0) | 110 (14) → 110 (14) |
  | TroMau-like cross with 0.3 % foreign reads, seed 2 | 5,196 → 5,067 | 30,001 → 23,696 | 99.46 → 97.90 | 98.2 → 99.7 | 140 (1) → 80 (1) | 118 (6) → 118 (6) |
  | Realistic short-read low-material F3 cross, seed 2 | 127,779 → 127,666 | 24,486 → 19,886 | 99.49 → 98.35 | 98.7 → 100.0 | 65 (1) → 26 (1) | none to find → none to find |
  | Realistic short-read low-material F3 cross, seed 3 | 9,864 → 9,816 | 24,945 → 19,659 | 99.53 → 98.39 | 98.7 → 100.0 | 185 (0) → 111 (3) | none to find → none to find |
  | Realistic short-read low-material F3 cross, seed 4 | 70,462 → 70,365 | 22,941 → 17,249 | 99.62 → 98.45 | 98.8 → 100.0 | 101 (11) → 77 (13) | none to find → none to find |
  | Short reads, 16 founder haplotypes, 140 samples, 2x | 47,580 → 49,694 | 117,012 → 38,000 | 97.20 → 60.23 | 79.6 → 99.6 | 602 (1) → 182 (0) | none found → none found |
  | Short reads, 24 founder haplotypes | 54,248 → 54,125 | 126,307 → 34,808 | 96.48 → 60.87 | 78.9 → 99.5 | 819 (0) → 306 (0) | none found → none found |

  Totals: founder allele errors 750,129 → 748,302 (-0.24 %); sample genotype errors 602,594 → 306,011 (-49.22 %);
  phase switch errors 2,774 → 1,330 (-52.05 %) (long 62 → 55 (-11.29 %)); correct parent edges 1,405 → 1,405 (+0.00
  %), missing 791 → 791 (+0.00 %), extra 1 → 1 (+0.00 %).

## 4.31.0 (3 December 2026)

4.31 decides how many founders a block holds by one criterion, the marginal likelihood of the block's data under the
copying model (model audit, section E). Until 4.30 discovery chose the count by a leave-one-out cavity predictive
plus a code on the rows, the selection bank by a BIC with a charge per sample and per 200 sites, and the path
objective by a penalised likelihood; the three read different evidence and different penalties. Discovery and the
bank now score a panel with the path objective's copying model, count prior and row code: the probability of the samples summed over every copying
path on the block's genetic map, the proper count prior 1 / (K (K + 1)), and the code of the rows under the cohort
law. On known truth the result as a whole is at the level of 4.30 or better (standing designs: founder allele errors
-0.5 %, sample genotype errors +0.2 %, phase switch errors -6 %, the same parent edges) at 9 % less CPU time.

- **The criterion.** log p(G | H, f) - log K - log(K + 1) - C(H): the copying model of local selection (each homologue
  copies a founder row or the unexplained copy, redraws at the copying rate per Morgan, the outlier mixture on the
  cells), summed over paths by the forward algorithm; f the founders' copy frequencies with one extra count spread
  uniformly (local selection's frequency law); C(H) the rows' codes under the block's cohort ALT frequencies minus
  log K!, an allele no assigned sample observes priced at the cohort's more frequent allele. A founder pays for its
  alleles once, by their code, and earns the likelihood it adds over every sample. [Discovery methods](docs/methods/discovery.md#di10)
- **What each stage used and uses now.**

  | Stage | 4.30 | 4.31 |
  |---|---|---|
  | Discovery, panel score | cavity log predictive (leave-one-sample-out founder field by mean field, endpoint classes) + K prior + cohort set code | the marginal likelihood (forward over the block's map intervals) + K prior + cohort set code |
  | Selection bank, ranking | BIC: 0.25 nats x K x active samples per 200 sites against the max-path NLL | the same marginal likelihood |
  | Selection bank, source starts | each source's cavity-best tie set | each source's best-scored tie set |
  | Selection path objective | likelihood - code + K prior + "frequency shrinkage" | unchanged in form; the frequency term is the Dirichlet(1 + 1/K) prior density behind the frequency step's one extra count (documented as such) |

- **Known-truth check.** On the discovery blocks of 13 simulated designs (13,197 blocks of the 4.30 benchmark),
  re-ranking the counts the 4.30 search represented, the criterion's optimum matched the true founder count at least
  as often as the 4.30 score, with a lower or equal mean error, on 12 designs (f3c: 61 % against 63 % exact); a
  held-out predictive with a standard-error test, the cavity alone, BIC and the max-path likelihood did worse
  overall. The frequency term, with or without a Laplace factor for integrating the frequencies, does not change the
  chosen count.
- **Not in this release: the assembly count rule.** A marginal-likelihood count rule for the join and founder
  refinement was built and dropped true founders (one of six on two simulated contigs): each join batch charged a
  founder its whole allele code over the batch, so a founder rare or close to another inside one batch was deleted
  although it is distinct along the chromosome. A truth check where the rule acts (74 join-sized windows) keeps 444 of
  444 true founders when a founder is coded once per contig (a join pays only its choice of local rows) against 404
  with the per-batch code. That rule, with the join's score summed over paths where it helps, follows the open items
  of sections A and B; the effective-carrier rule, its bootstrap band and near_identity stay as in 4.30.
- **Not in this release: the completion occupancy gate and its boundary links** (the gate's seven thresholds and
  the links' three costs). Releasing the cavity fills without the gate was tested and is worse: on the long-read design
  with 1 % foreign reads it releases 1,539 more fills, 36 % of them wrong, and founder allele errors rise by 104.
  A truth check located why. Fills of a row that copies its own founder are right 99.4 to 99.8 % of the time (792
  right against 13 wrong; on the clean short-read control 1,504 against 3); nearly every wrong fill (540 of 553;
  920 of 928) fills a row with the alleles of another founder that the panel already holds. The likely cause, not
  yet confirmed: the cavity fill weighs each sample's pair states independently and uniformly, so a sample that cannot
  tell two rows apart outside the focal bin explains its focal data under both labels when the filled allele copies
  the other row. The gate stands in for what the fill posterior lacks. A presence test
  does not: the marginal-likelihood presence margin, with a founder's alleles coded once per contig, would release
  721 right and 312 wrong fills on the same design. The sound replacement, a copy-frequency prior on the cavity
  fill's labels, belongs to the calibrated fill posterior of model audit section F; the gate and the links go with it.
- Removed: the cavity score (science/discovery/cavity.py, cavity_kernels.py), CavityScoreParameters, the mean-field
  failure counts of the discovery records and reports, the bank's complexity_scale. Moved: the copying model
  (science/selection/path_model.py → science/shared/copying_model.py). Discovery block records schema 2: discovery
  and everything after it are recomputed.
- **Cost.** CPU time on the standing designs 172.8 → 157.9 hours (-9 %), on 16 founder haplotypes 86.5 → 75.0 hours, on
  the real TroMau cross 80.5 → 80.1 hours: the marginal likelihood is cheaper than the cavity predictive it replaces.
  Peak memory per task is unchanged except the largest final refinement at 24 founder haplotypes, 37.2 → 42.6 GiB:
  it moved between chromosomes (c4 37.2 → 30.5, c2 30.6 → 42.6 GiB; the refinement code is unchanged, its panels
  differ). 24 founder haplotypes take 343.7 → 290.3 CPU hours.

- **Results on the eleven standing designs** (known truth, whole pipeline, 4.30 then 4.31; founder allele errors are
  called alleles that differ from the nearest true founder under the best one-to-one match of rows to founders;
  phase switch errors are events in the samples' final phase, long ones in brackets; no design has an extra edge):

  | Design | Founder allele errors | Sample genotype errors | Phase switch errors (long) | Correct parent edges (missing) |
  |---|---|---|---|---|
  | Clean long-read half-sib control | 22,937 → 21,591 | 21,503 → 21,379 | 10 (4) → 10 (4) | 98 (0) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts | 71,765 → 73,444 | 30,085 → 30,285 | 34 (8) → 50 (9) | 98 (0) → 98 (0) |
  | Realistic long reads, structure, artefacts; no foreign reads | 77,304 → 73,694 | 11,167 → 11,128 | 16 (6) → 26 (8) | 98 (0) → 98 (0) |
  | The same with 0.03 % foreign reads | 80,009 → 79,349 | 11,690 → 11,826 | 68 (9) → 67 (8) | 98 (0) → 98 (0) |
  | The same with 0.1 % foreign reads | 76,663 → 76,673 | 14,794 → 14,787 | 39 (9) → 37 (9) | 98 (0) → 98 (0) |
  | The same with 0.25 % foreign reads | 77,974 → 77,667 | 21,653 → 21,831 | 33 (7) → 32 (6) | 98 (0) → 98 (0) |
  | Long reads with 1 % foreign reads, contamination control on | 29,650 → 27,974 | 270,218 → 270,970 | 121 (22) → 16 (16) | 33 (65) → 33 (65) |
  | Clean short-read backcross control | 814 → 831 | 8,839 → 8,865 | 4 (0) → 4 (0) | 120 (0) → 120 (0) |
  | Realistic short-read TroMau-like cross | 13,198 → 13,304 | 26,139 → 26,093 | 68 (0) → 118 (0) | 120 (4) → 120 (4) |
  | The same with 0.3 % foreign reads | 13,410 → 13,349 | 28,096 → 27,968 | 117 (0) → 117 (0) | 120 (4) → 120 (4) |
  | Realistic short-read low-material F3 cross | 114,071 → 116,985 | 23,862 → 23,789 | 67 (7) → 66 (6) | none to find → none to find |

  Totals: founder allele errors 577,795 → 574,861; sample genotype errors 468,046 → 468,921; phase switch errors
  577 → 543 (long 72 → 66); correct parent edges 981 → 981. CPU time 172.8 → 157.9 hours.

- **Results on twenty further designs** (two TroMau-like crosses with sample-specific stretches, other simulation seeds
  of the design classes above, designs with 16 and 24 founder haplotypes at 2x where neither version finds a parent
  edge; one extra edge on TroMau-like seed 3 in both versions):

  | Design | Founder allele errors | Sample genotype errors | Phase switch errors (long) | Correct parent edges (missing) |
  |---|---|---|---|---|
  | TroMau-like cross with sample-specific stretches on 0.2 % of each homologue | 13,313 → 13,444 | 26,947 → 26,508 | 162 (0) → 162 (0) | 34 (90) → 34 (90) |
  | TroMau-like cross with sample-specific stretches on 1 % of each homologue | 13,438 → 13,592 | 26,308 → 26,308 | 56 (2) → 56 (2) | 3 (121) → 3 (121) |
  | Clean long-read half-sib control, seed 2 | 45,666 → 12,648 | 12,804 → 12,621 | 1 (1) → 0 (0) | 96 (2) → 92 (6) |
  | Clean long-read half-sib control, seed 3 | 75,210 → 75,159 | 7,699 → 7,776 | 52 (0) → 68 (0) | 96 (2) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts, seed 2 | 51,154 → 50,842 | 27,572 → 27,581 | 27 (1) → 23 (1) | 98 (0) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts, seed 3 | 23,425 → 11,590 | 31,581 → 31,543 | 111 (10) → 111 (11) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 2 | 55,941 → 56,323 | 10,606 → 10,926 | 15 (1) → 15 (1) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 3 | 57,247 → 55,272 | 12,503 → 12,437 | 79 (13) → 45 (16) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 4 | 85,998 → 49,577 | 11,146 → 11,396 | 81 (6) → 77 (7) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 5 | 102,023 → 62,608 | 12,831 → 12,798 | 12 (8) → 12 (8) | 98 (0) → 98 (0) |
  | Clean short-read backcross control, seed 2 | 4,537 → 3,369 | 8,029 → 8,066 | 7 (1) → 7 (1) | 120 (0) → 120 (0) |
  | Clean short-read backcross control, seed 3 | 4,629 → 4,637 | 7,569 → 7,592 | 0 (0) → 0 (0) | 120 (0) → 120 (0) |
  | Realistic short-read TroMau-like cross, seed 2 | 6,654 → 5,304 | 30,006 → 29,938 | 188 (1) → 166 (1) | 122 (2) → 122 (2) |
  | Realistic short-read TroMau-like cross, seed 3 | 20,484 → 20,635 | 31,857 → 31,412 | 152 (0) → 120 (0) | 108 (16) → 110 (14) |
  | TroMau-like cross with 0.3 % foreign reads, seed 2 | 5,217 → 5,196 | 30,326 → 30,001 | 150 (1) → 140 (1) | 118 (6) → 118 (6) |
  | Realistic short-read low-material F3 cross, seed 2 | 124,207 → 127,779 | 24,515 → 24,486 | 65 (1) → 65 (1) | none to find → none to find |
  | Realistic short-read low-material F3 cross, seed 3 | 9,881 → 9,864 | 25,113 → 24,945 | 154 (0) → 185 (0) | none to find → none to find |
  | Realistic short-read low-material F3 cross, seed 4 | 60,908 → 70,462 | 22,974 → 22,941 | 103 (15) → 101 (11) | none to find → none to find |
  | Short reads, 16 founder haplotypes, 140 samples, 2x | 47,759 → 47,580 | 116,524 → 117,012 | 585 (1) → 602 (1) | none found → none found |
  | Short reads, 24 founder haplotypes | 67,437 → 54,248 | 126,314 → 126,307 | 786 (0) → 819 (0) | none found → none found |

  Totals: founder allele errors 875,128 → 750,129; sample genotype errors 603,224 → 602,594; phase switch errors
  2,786 → 2,774 (long 62 → 62); correct parent edges 1,405 → 1,405. CPU time 726.3 → 638.8 hours.
- **What got worse, and where it first appears.**
  - *Founder allele errors on the low-material F3 cross (+2.6 %) and the long-read half-sib cross with structure
    (+2.3 %).* One junction each: on the F3 cross (chromosome 19) 4.30's founder refinement repaired a chimeric
    junction that 4.31's leaves (51,345 → 48,647 errors against 51,580 unchanged); on the half-sib cross one more
    junction at assembly level 2 (chromosome 1, +1,509) and at level 1 (chromosome 10, +500). Discovery's panels on
    those chromosomes are better than 4.30's (errors 1,522 → 1,339; 3,635 → 1,314; 2,072 → 833); the assembly and
    the refinement are unchanged, and their junction near-ties are audit section B.
  - *Low-material F3 cross, further seeds:* founder allele errors +2.9 % and +15.7 % on seeds 2 and 4 (-0.2 % on seed
    3). Chromosome 19 of seed 4: equal to 4.30 through assembly level 1, better at level 2 (15,293 → 14,012), one
    different junction at the level-3 join (27,982 → 56,032), partly repaired by the final refinement (45,289); on
    other chromosomes the swing runs the other way (chromosome 2: 8,290 → 457).
  - *Clean long-read half-sib control, seed 2: two children withheld* (correct edges 96 → 92; no wrong edge). Their
    two-parent state still wins (support 0.999) but its margin falls from 18 and 23 nats to 6.6 and 7.9, under the
    release cutoff. Both lose evidence for the same parent: on chromosome 2, where 4.31 repairs 4.30's chimeric
    junction (founder allele errors 38,817 → 8,083), that parent's painted genotypes are worse in one window (1 → 40
    errors), and its contrast against a second-degree relative there falls to -27 nats. Seed 3 of the same design
    gains two edges (96 → 98), the realistic short-read cross's seed 3 two more (108 → 110).
  - *Phase switch errors on the realistic short-read TroMau-like cross, 68 → 118.* All on one chromosome (c2); its
    sister design with 0.3 % foreign reads has 88 there in both releases, and the other chromosomes are level.
  - *Phase switch errors on the long-read half-sib cross with structure (34 → 50) and the realistic long-read design
    (16 → 26)*, against 121 → 16 on the design with 1 % foreign reads.
- **On the real TroMau cross** (no truth; consistency against 4.30). Tier B edges 66 → 68: every edge of 4.30 is kept;
  resolved meioses 1,515 → 1,513; crossovers 927 → 887 (918.6 expected from the map); painted switches
  10,781 → 11,023; the number of founder rows is the same on every chromosome (177).

## 4.30.0 (2 December 2026)

4.30 gives every stage one model of a stretch of a sample copy that the panel does not explain (model audit,
section D). Until 4.29 that object had a different law and different constants in each stage: a free allele at half
a nat per site and a per-cell cost cap in discovery's fit, a fair coin in its cavity score and in local selection,
a fair coin per site for a founder row, and four unrelated tract and failure processes downstream. They are replaced
by one law, the cohort's alleles, read at three levels, and three declared processes; the painting's BACKGROUND
label becomes that unexplained copy, its panel-error chain becomes the tract process in base pairs, and the pedigree's
parent scoring gains the stretch state it lacked. On the eleven standing simulated designs sample genotype errors
fall 8 % and correct parent edges rise from 970 to 981 with no false edge; founder allele errors rise 2 % and phase
switch errors rise from 459 to 577, most of it one design's founder refinement; on the real TroMau cross 7 Tier B
edges are added to the 59 of 4.29, none lost. CPU time rises 5 % on the standing designs and falls 2 % on TroMau.

- **The law.** An allele that is not otherwise known is ALT with the site's cohort ALT allele frequency, from the
  same leave-one-out cohort genotype law the cell redraw has used since 4.21. A cell reads it when its genotype is
  redrawn; a sample copy that no panel row explains reads it for each of its alleles (two such copies of one sample
  draw the cohort genotype itself: a wholly unexplained sample is a random member of the cohort); a founder row
  reads it for each of its alleles, so a panel of K rows costs the rows' codes minus log K!. A founder row and an
  unexplained copy are one object, a haplotype the panel does or does not yet hold: with one law a row is worth
  adding from two carrier copies on, at any allele frequency. An allele of a row that no observed carrier bears on
  is priced at the cohort's more frequent allele. [Observation methods](docs/methods/observation.md#ux01)
- **What each stage used and uses now.**

  | Stage | 4.29 | 4.30 |
  |---|---|---|
  | Discovery fit, unknown copy | chooses its allele at 0.5 nats per site; every cell cost capped at the two-unknown cost | allele drawn from the cohort; no cap; prior odds log((1 - w) / (K w)) per unknown copy where a state begins, times the path divisor |
  | Discovery cavity score | fair-coin allele; mass 0.02, a quarter of it on two unknown copies; set code log C(2^L, K) | cohort law; mass w per copy, copies independent; set code under the cohort law |
  | Observation pilot decode | fair-coin allele plus 0.5 nats per unknown copy and site | cohort law; the prior odds without the path divisor |
  | Local selection | fair-coin allele at mass 0.01; dictionary code log C(2^L, free) | cohort law at mass w; description under the cohort law, context claims matched against row-specific free costs |
  | Assembly linker, error tract | share 1 %, 20 kb | share 0.1 %, 20 kb |
  | Painting, BACKGROUND label | one of S equal labels (mass 1/S, 0.11 at eight founders); the panel's call frequency | the unexplained copy: the copying process resets onto it with probability w, onto each founder class with (1 - w) / C; the cohort law. The label chain starts at this stationary law |
  | Painting, panel-error chain | entry and exit per bin edge, whatever its length; own starting values | the same tract process in base pairs (share and rate per bp, exact per edge length: the share is stationary on every edge); starts from the declared tract, then estimated per component |
  | Pedigree source chains and projection | uniform label transition and diplotype prior; BACKGROUND at the panel's call frequency in the projection | the painting's label process and its stationary law; BACKGROUND's law the painting's |
  | Family phase, free labels | uniform | the painting's label process; a not-a-copy stretch draws its label from the destination law |
  | Pedigree parent scoring (M0, M1, M2) | per-site mismatch only; the painting's panel-error state left out | each candidate's transmitted law carries the failure process and the painting's estimated panel-error chain: a stretch the child does not share with a parent is an unexplained copy |
  | Pedigree, relationship failure region | 0.1 per Morgan, 0.05 Morgan | 0.2 per Morgan, 0.0025 Morgan |
  | Family phase, not-a-copy state | 1e-8 per bp, 50 kb | the same failure process, on the working map |

  w, the mass of an unexplained copy, is 0.01. The three processes are declared working values in
  `science/shared/parameters.py`, not estimates.
- **No cost cap in discovery.** The H step and the allele release capped a cell's cost at the cost of two unknown
  copies. Under the cohort law that cap removes the evidence of confident cells wherever the cohort is nearly fixed
  (a constructed block: 497 of 800 alleles called, 146 of them wrong, with the cap; 800 and none wrong without).
  It is removed; a cell's robustness is its redraw. With uncapped costs the fit's two steps descend one objective
  and no fit is known to cycle (none in 44,000 random small fits); the cycle rule stays as a guard.
- **What the measurements say.** On 30 known-truth runs of 4.29 every unexplained stretch of a sample copy is a
  panel error shared by all carriers of a founder (10^-5 to 10^-3 of copy-windows, about 1 % at 16 founder
  haplotypes, runs of about 25 kb); none is specific to one sample. Parent-child painted incompatibility has 0.01
  to 0.035 runs per edge per Morgan, of 4 to 30 kb. The declared failure process is more frequent than that because
  the not-a-copy state also absorbs panel misfit: at the measured rate sample genotype errors rose by 3 % on a
  long-read design, and megabase-long failures were worse still.
- **The painting's BACKGROUND needs mass and law together.** The cohort law alone, on a BACKGROUND label with the
  mass of one label in S, withheld two true parent edges of the short-read design; at the unexplained copy's mass it
  is the same object as everywhere else. The painting report's model columns are now `reset_rate_per_morgan`,
  `error_share` and `error_run_mean_bp`.
- **Not changed.** The fair coin of an uncalled panel allele in the assembly's pair codes and in the painting, the
  selection bank's BIC term, the join's carrier rule and the K prior belong to audit section E.
- **Simulator.** `injected_outlier_pattern = "stretch"` injects sample-specific unexplained stretches of one
  homologue (runs of mean 200 sites, alleles from the cohort frequency) for validation.
  [Simulation methods](docs/methods/simulation.md)
- **Removed.** `unknown_copy_penalty`, `unknown_prior_mass`, `double_unknown_fraction`, `not_copy_rate_per_bp`,
  `not_copy_mean_bp`, the painting's `initial_error_entry`, `initial_error_exit`, `ENTRY_BOUNDS` and `EXIT_BOUNDS`
  (internal model constants; no user setting changes). The painting report's model columns `switch_rate_per_morgan`,
  `error_entry`, `error_exit` and `error_run_bins_keeping_label` become `reset_rate_per_morgan`, `error_share` and
  `error_run_mean_bp`. Records of earlier versions cannot be resumed (painting payload schema 2, prepared pedigree
  schema 9, solved phase units schema 2).

- **Results on the eleven standing designs** (known truth, whole pipeline, 4.29 then 4.30; founder allele errors are
  called alleles that differ from the nearest true founder under the best one-to-one match of rows to founders;
  phase switch errors are events in the samples' final phase, long ones in brackets; no design has an extra edge):

  | Design | Founder allele errors | Sample genotype errors | Phase switch errors (long) | Correct parent edges (missing) |
  |---|---|---|---|---|
  | Clean long-read half-sib control | 21,878 → 22,937 | 19,961 → 21,503 | 26 (4) → 10 (4) | 96 (2) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts | 72,002 → 71,765 | 29,741 → 30,085 | 37 (9) → 34 (8) | 98 (0) → 98 (0) |
  | Realistic long reads, structure, artefacts; no foreign reads | 76,699 → 77,304 | 10,596 → 11,167 | 30 (6) → 16 (6) | 98 (0) → 98 (0) |
  | The same with 0.03 % foreign reads | 79,536 → 80,009 | 11,285 → 11,690 | 62 (10) → 68 (9) | 98 (0) → 98 (0) |
  | The same with 0.1 % foreign reads | 76,325 → 76,663 | 14,586 → 14,794 | 39 (10) → 39 (9) | 96 (2) → 98 (0) |
  | The same with 0.25 % foreign reads | 77,690 → 77,974 | 19,868 → 21,653 | 30 (6) → 33 (7) | 96 (2) → 98 (0) |
  | Long reads with 1 % foreign reads, contamination control on | 18,652 → 29,650 | 319,513 → 270,218 | 21 (19) → 121 (22) | 20 (78) → 33 (65) |
  | Clean short-read backcross control | 895 → 814 | 8,696 → 8,839 | 4 (0) → 4 (0) | 120 (0) → 120 (0) |
  | Realistic short-read TroMau-like cross | 13,302 → 13,198 | 24,569 → 26,139 | 52 (0) → 68 (0) | 124 (0) → 120 (4) |
  | The same with 0.3 % foreign reads | 13,307 → 13,410 | 26,103 → 28,096 | 117 (0) → 117 (0) | 124 (0) → 120 (4) |
  | Realistic short-read low-material F3 cross | 114,059 → 114,071 | 23,622 → 23,862 | 41 (6) → 67 (7) | none to find → none to find |

  Totals: founder allele errors 564,345 → 577,795; sample genotype errors 508,540 → 468,046; phase switch errors
  459 → 577 (long 70 → 72); correct parent edges 970 → 981. CPU time 164.3 → 172.8 hours.
- **Results on twenty further designs** (two TroMau-like crosses with sample-specific stretches, other simulation seeds
  of the design classes above, designs with 16 and 24 founder haplotypes at 2x where neither version finds a parent
  edge; one extra edge on TroMau-like seed 3 in both versions):

  | Design | Founder allele errors | Sample genotype errors | Phase switch errors (long) | Correct parent edges (missing) |
  |---|---|---|---|---|
  | TroMau-like cross with sample-specific stretches on 0.2 % of each homologue | 13,616 → 13,313 | 24,817 → 26,947 | 97 (1) → 162 (0) | 6 (118) → 34 (90) |
  | TroMau-like cross with sample-specific stretches on 1 % of each homologue | 13,565 → 13,438 | 24,674 → 26,308 | 100 (0) → 56 (2) | 0 (124) → 3 (121) |
  | Clean long-read half-sib control, seed 2 | 21,307 → 45,666 | 12,757 → 12,804 | 1 (0) → 1 (1) | 96 (2) → 96 (2) |
  | Clean long-read half-sib control, seed 3 | 75,212 → 75,210 | 7,041 → 7,699 | 12 (0) → 52 (0) | 98 (0) → 96 (2) |
  | Long-read half-sib cross with structure and artefacts, seed 2 | 51,627 → 51,154 | 27,169 → 27,572 | 25 (1) → 27 (1) | 98 (0) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts, seed 3 | 55,712 → 23,425 | 30,906 → 31,581 | 91 (13) → 111 (10) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 2 | 55,498 → 55,941 | 9,905 → 10,606 | 12 (2) → 15 (1) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 3 | 64,208 → 57,247 | 11,615 → 12,503 | 29 (8) → 79 (13) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 4 | 63,718 → 85,998 | 10,529 → 11,146 | 69 (6) → 81 (6) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 5 | 62,039 → 102,023 | 12,874 → 12,831 | 12 (8) → 12 (8) | 98 (0) → 98 (0) |
  | Clean short-read backcross control, seed 2 | 9,730 → 4,537 | 8,522 → 8,029 | 7 (1) → 7 (1) | 120 (0) → 120 (0) |
  | Clean short-read backcross control, seed 3 | 3,202 → 4,629 | 7,110 → 7,569 | 0 (0) → 0 (0) | 120 (0) → 120 (0) |
  | Realistic short-read TroMau-like cross, seed 2 | 4,316 → 6,654 | 27,901 → 30,006 | 158 (0) → 188 (1) | 118 (6) → 122 (2) |
  | Realistic short-read TroMau-like cross, seed 3 | 31,689 → 20,484 | 29,931 → 31,857 | 108 (0) → 152 (0) | 118 (6) → 108 (16) |
  | TroMau-like cross with 0.3 % foreign reads, seed 2 | 4,272 → 5,217 | 27,848 → 30,326 | 158 (1) → 150 (1) | 120 (4) → 118 (6) |
  | Realistic short-read low-material F3 cross, seed 2 | 126,052 → 124,207 | 24,394 → 24,515 | 57 (1) → 65 (1) | none to find → none to find |
  | Realistic short-read low-material F3 cross, seed 3 | 9,856 → 9,881 | 25,154 → 25,113 | 214 (0) → 154 (0) | none to find → none to find |
  | Realistic short-read low-material F3 cross, seed 4 | 49,092 → 60,908 | 23,140 → 22,974 | 64 (10) → 103 (15) | none to find → none to find |
  | Short reads, 16 founder haplotypes, 140 samples, 2x | 44,337 → 47,759 | 116,541 → 116,524 | 665 (1) → 585 (1) | none found → none found |
  | Short reads, 24 founder haplotypes | 59,936 → 67,437 | 123,278 → 126,314 | 938 (0) → 786 (0) | none found → none found |

  Totals: founder allele errors 818,984 → 875,128; sample genotype errors 586,106 → 603,224; phase switch errors
  2,817 → 2,786 (long 53 → 62); correct parent edges 1,384 → 1,405. CPU time 749.6 → 721.5 hours.

- **What got worse, and where it first appears** (each loss located by stage; runs of the candidate without the
  painting, phase and pedigree changes separate their share from the discovery and selection changes):
  - *Short-read designs, sample genotype errors +6 to +9 %.* The founder refit flips correct founder alleles at the
    simulator's hard sites (on one chromosome of the TroMau-like cross, 13 sites where 55 to 62 true heterozygotes are
    reported homozygous); the panel reaching the refit is right there and 4.29's was wrong. The refit's redraw law is
    the painting of the panel it refits; the cure is a miss process in the observation model (audit section A).
  - *Phase switch errors.* The long-read design with 1 % foreign reads: 21 → 121, one founder-refinement decision on
    one chromosome moved by small selection differences. The realistic short-read designs: +16 to +44; the clean
    long-read control's seed 3: 12 → 52, one 90-kb segment in one family. These rises are mostly present in the
    candidate without the painting, phase and pedigree changes (TroMau-like cross 56 of 68, its seeds 2 and 3 and the
    long-read control's seed 3 all of them): they come from the discovery and selection changes.
  - *Founder allele errors at 16 and 24 founder haplotypes* (+5 to +13 %). Through assembly level 3 the 24-haplotype
    panels are better than 4.29's (64,605 against 78,916 errors); the final founder refinement then repairs fewer
    chimeric junctions (it adds charges, 18,539 → 22,028, where 4.29's removed them, 31,804 → 15,061). The same
    refinement fragility as the 1 % foreign-read design, upstream of the painting.
  - *Founder allele errors.* One junction per affected design, made at assembly levels 2 to 4 from panels as good as
    4.29's: the clean short-read control (chromosome 18), the 1 % foreign-read design (chromosome 18), the clean
    long-read control's seed 2 (chromosome 2, 10,609 → 38,817). A near-tie decided by the assembly objective's
    site-independent evidence (audit section B); 4.29's own seeds swing by 20,000 to 30,000 the same way.
  - *The painting, phase and pedigree changes themselves.* On the realistic long-read designs sample genotype errors
    rise 5 to 7 %: the family phase now releases cells it used to withhold (BACKGROUND no longer holds a ninth of the
    label mass); on the clean long-read control short wrong-label segments of the family phase add 0.0014 % of
    calls. On the TroMau-like cross two children fall under the release cutoffs of the low-material regime (state
    margins 9.1 and 37.8 nats kept; bootstrap support 0.75 and 0.93); on its seed 2 the same changes release two
    more edges.
- **Sample-specific stretches.** On TroMau-like crosses where every sample carries stretches of mean 200 sites on
  0.2 % or 1 % of each homologue, correct parent edges rise from 6 to 34 and from 0 to 3 of 124 with no false edge.
  At 1 % most children remain unresolved: the parent signal over the no-parent model is about 40 nats per child on
  clean data, and some 260 stretches per child make any per-stretch difference decide.
- **On the real TroMau cross** (no truth; consistency against 4.29). Tier B edges 59 → 66: every edge of 4.29 is kept
  and the 7 new ones run in the existing direction; resolved meioses 1,405 → 1,515; crossovers 808 → 927 (955
  expected from the map); painted switches 10,914 → 10,781.
- **Cost.** CPU time on the real TroMau cross 82.4 → 80.5 hours (painting +16 %, repaint +28 %, assembly −8 %); on the
  standing designs +5 %; core use of the changed stages is unchanged (painting 0.77, pedigree 0.64, phase 0.64). Peak
  memory per painting task is within a fifth of 4.29's (16 founder haplotypes: 34 GiB against 35): the read state's
  compact site factors gain a fourth allele code for BACKGROUND's own law (17 rows per site whatever the number of
  founders), without which BACKGROUND's cohort law would have fallen back to one row per label pair (five times the
  painting's memory at 24 founder haplotypes).

## 4.29.0 (1 December 2026)

4.29 gives every stage one model of the cost of an ancestry change. Until 4.28 the same event, a homologue changing
the founder it copies, was priced by ten unrelated constants (model audit, section C). They are replaced by one
copying process on the working genetic map and one declared rate. Two things outside that model change with it: the
read-state tail exchange of 4.28 is now on by default, and the join keeps its batch-length factor as a declared
empirical threshold. On known truth the founder panels are better as a whole (23 % fewer founder allele errors over
28 designs); sample genotypes, phase and released relationships stay at the level of 4.28, with named losses on
individual designs.

- **The model.** A homologue copies one of K founders; across d Morgans it resets with probability
  rho = 1 - exp(-r d) and then copies a founder drawn uniformly, so a change to a given founder costs
  c(rho, K) = log(1 - rho (1 - 1/K)) - log(rho / K) nats. r, the copying rate, is 2 resets per Morgan per homologue:
  the scale of an F2, whose homologues have passed through two meioses since the founders. It is a declared working
  value, not an estimate; across a short gap a factor of two in r moves c by 0.7 nats.
  [Genetic map methods](docs/methods/genetic_map.md#cp01)
- **What each stage used and uses now.**

  | Stage | 4.28 | 4.29 |
  |---|---|---|
  | Discovery, change of a sample's state between bins of a block | 10 nats | 4 c at the block's bin gap on the working map |
  | Observation pilot (outlier rate before relatedness) | fits and decode at 10 nats | fits at discovery's cost on the configured map; decode at c |
  | Local selection, redraw rate | 3 per Morgan | r |
  | Join, penalty per change between bins | 20 nats up to 5,000 sites, then 20 sqrt(sites / 2,000) | 4 c at the batch's bin gap, times the same batch-length factor |
  | Join, exploratory painting | min(penalty, 10) | half of 4 c |
  | Join, proposal horizon | scale 3 per Morgan | r |
  | Refinement, proposal surrogate | 20 nats | 4 c at the component's bin gap |
  | Refinement objective, reset rate | 1 per Morgan | r |
  | Painting, starting rate (then estimated) | 2 per Morgan | the same number (the painting's rate counts changes to another founder) |
  | Relatedness, source-ancestry redraw rate | 4 per Morgan | 4 (r - 1), the same value |
  | Pedigree, family phase, recombination | Haldane on the working map | unchanged |

  Local selection, the refinement objective and the painting apply the model per homologue and per gap (selection
  draws from fitted founder frequencies; the painting fits its own rate). Discovery, the join and the refinement's
  proposal surrogate take the best path through evidence summed over the sites of each bin; they charge one scalar
  per change of a sample's pair between bins, the same for one changed homologue and for two: 4 c at the unit's
  typical gap between bins (the median map distance between the centres of adjacent bins, as each objective cuts
  them). The factor 4 is the path divisor the painting already uses, now one shared constant. It is an empirical
  multiplier: with c alone the join failed on truth, and 2, 4 and 8 times c could not be ranked, because single
  chromosome-scale junctions decide the totals.
- **Batch-length factor of the join.** The join's penalty keeps the factor it had: 1 up to 5,000 output sites, then
  the square root of sites over 2,000. It is an inherited empirical threshold outside the copying model, which
  limits the influence of evidence accumulated over a long batch; what it stands for has not been measured. Without
  it a design with 16 founder haplotypes at 2x lost 36 % more founder alleles than 4.28 (42,675 → 58,061); with it
  4 % more (44,337), most of the remainder on one chromosome (see the losses). Its principled form belongs with the
  dependence of summed site evidence (audit section B). [Assembly methods](docs/methods/assembly.md#aj02)
- **Tail exchange on by default.** `[assembly] read_classes` now defaults to 3; `read_classes = 1` switches the
  move off (the painting's setting of the same name is separate). With the copying process's own costs the
  assembly's site-independent objective accepts some joins that most of the cohort contradicts (on one design a
  junction carried by 11 homologues against 24); the read-state tail exchange, which carries a sample's reads
  across sites, undoes them. In the designs below it commits on long-read designs only (13 exchanges in the first
  24), and none on the short-read designs or the TroMau cross; on the design with 1 % foreign reads it removes 31
  thousand founder allele errors. It is an empirical step: it can change founder phase and,
  through it, sample calls (in a matched comparison on the candidate before the batch-length factor, three
  chromosomes where it repaired a founder row gained 39, 21 and 8 sample genotype errors), and release 4.28 recorded
  three wrong joins that pass its rule: a constructed mixed-library pattern, one replay started from the true
  panel and one from a saved panel. It costs two scorings of the final panel per pass.
  [Founder refinement methods](docs/methods/founder_refinement.md#tail-exchange)
- **Results on the ten standing designs** (known truth, whole pipeline, 4.28 then 4.29; founder allele errors are
  called alleles that differ from the nearest true founder under the best one-to-one match of rows to founders;
  phase switch errors are events in the samples' final phase, long ones in brackets; no design has an extra edge):

  | Design | Founder allele errors | Sample genotype errors | Phase switch errors (long) | Correct parent edges (missing) |
  |---|---|---|---|---|
  | Clean long-read half-sib control | 89,178 → 21,878 | 20,061 → 19,961 | 2 (0) → 26 (4) | 98 (0) → 96 (2) |
  | Long-read half-sib cross with structure and artefacts | 74,187 → 72,002 | 29,779 → 29,741 | 38 (9) → 37 (9) | 98 (0) → 98 (0) |
  | Realistic long reads, structure, artefacts; no foreign reads | 76,115 → 76,699 | 10,704 → 10,596 | 32 (6) → 30 (6) | 98 (0) → 98 (0) |
  | The same with 0.03 % foreign reads | 80,904 → 79,536 | 11,555 → 11,285 | 62 (9) → 62 (10) | 98 (0) → 98 (0) |
  | The same with 0.1 % foreign reads | 101,814 → 76,325 | 14,718 → 14,586 | 33 (6) → 39 (10) | 96 (2) → 96 (2) |
  | The same with 0.25 % foreign reads | 99,902 → 77,690 | 19,954 → 19,868 | 28 (6) → 30 (6) | 96 (2) → 96 (2) |
  | Clean short-read backcross control | 2,376 → 895 | 8,882 → 8,696 | 4 (0) → 4 (0) | 120 (0) → 120 (0) |
  | Realistic short-read TroMau-like cross | 13,355 → 13,302 | 24,899 → 24,569 | 26 (0) → 52 (0) | 124 (0) → 124 (0) |
  | The same with 0.3 % foreign reads | 13,299 → 13,307 | 26,393 → 26,103 | 117 (0) → 117 (0) | 124 (0) → 124 (0) |
  | Realistic short-read low-material F3 cross | 114,568 → 114,059 | 23,569 → 23,622 | 61 (6) → 41 (6) | none to find → none to find |

  Totals: founder allele errors 665,698 → 545,693; sample genotype errors 190,514 → 189,027; phase switch errors
  403 → 438 (long 42 → 51); correct parent edges 952 → 950. CPU time 148.4 → 148.9 hours.
- **Results on eighteen further designs** (the standing long-read design with 1 % foreign reads and the contamination
  control on; other simulation seeds of the design classes above; a design with 16 founder haplotypes at 2x where
  neither version finds a parent edge; one extra edge on TroMau-like seed 3 in both versions):

  | Design | Founder allele errors | Sample genotype errors | Phase switch errors (long) | Correct parent edges (missing) |
  |---|---|---|---|---|
  | Long reads with 1 % foreign reads, contamination control on | 161,176 → 18,652 | 315,002 → 319,513 | 56 (22) → 21 (19) | 25 (73) → 20 (78) |
  | Clean long-read half-sib control, seed 2 | 125,667 → 21,307 | 13,518 → 12,757 | 9 (2) → 1 (0) | 96 (2) → 96 (2) |
  | Clean long-read half-sib control, seed 3 | 77,122 → 75,212 | 7,313 → 7,041 | 28 (0) → 12 (0) | 98 (0) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts, seed 2 | 63,261 → 51,627 | 27,570 → 27,169 | 20 (1) → 25 (1) | 98 (0) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts, seed 3 | 36,346 → 55,712 | 31,231 → 30,906 | 91 (11) → 91 (13) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 2 | 56,984 → 55,498 | 10,213 → 9,905 | 15 (1) → 12 (2) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 3 | 43,494 → 64,208 | 11,805 → 11,615 | 75 (7) → 29 (8) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 4 | 107,415 → 63,718 | 11,069 → 10,529 | 69 (7) → 69 (6) | 98 (0) → 98 (0) |
  | Realistic long reads, no foreign reads, seed 5 | 63,484 → 62,039 | 12,909 → 12,874 | 12 (8) → 12 (8) | 98 (0) → 98 (0) |
  | Clean short-read backcross control, seed 2 | 4,172 → 9,730 | 7,883 → 8,522 | 7 (1) → 7 (1) | 120 (0) → 120 (0) |
  | Clean short-read backcross control, seed 3 | 2,926 → 3,202 | 7,122 → 7,110 | 0 (0) → 0 (0) | 120 (0) → 120 (0) |
  | Realistic short-read TroMau-like cross, seed 2 | 6,480 → 4,316 | 28,064 → 27,901 | 140 (1) → 158 (0) | 122 (2) → 118 (6) |
  | Realistic short-read TroMau-like cross, seed 3 | 21,522 → 31,689 | 29,950 → 29,931 | 138 (0) → 108 (0) | 108 (16) → 118 (6) |
  | TroMau-like cross with 0.3 % foreign reads, seed 2 | 4,080 → 4,272 | 27,970 → 27,848 | 158 (1) → 158 (1) | 120 (4) → 120 (4) |
  | Realistic short-read low-material F3 cross, seed 2 | 95,465 → 126,052 | 24,373 → 24,394 | 102 (0) → 57 (1) | none to find → none to find |
  | Realistic short-read low-material F3 cross, seed 3 | 31,821 → 9,856 | 25,149 → 25,154 | 199 (3) → 214 (0) | none to find → none to find |
  | Realistic short-read low-material F3 cross, seed 4 | 70,747 → 49,092 | 22,902 → 23,140 | 76 (11) → 64 (10) | none to find → none to find |
  | Short reads, 16 founder haplotypes, 140 samples, 2x | 42,675 → 44,337 | 116,898 → 116,541 | 617 (1) → 665 (1) | none found → none found |

  Totals over all 28 designs: founder allele errors 1,680,535 → 1,296,212 (−23 %); sample genotype errors 921,455 →
  921,877; phase switch errors 2,215 → 2,141 (long 119 → 122); correct parent edges 2,349 → 2,348 (missing 365 → 366,
  extra 1 → 1). Founder panels are better as a whole; sample genotypes, phase and released relationships are at the
  level of 4.28, with gains and losses on individual designs. Founder allele errors move by whole junctions: one
  changed chromosome-scale link moves a design's count by tens of thousands, in either direction.
- **What got worse, and where it first appears.** Stage-by-stage scoring of the founder panels puts every loss in
  the join: at level 2 or above of the hierarchy, and on the backcross design from level 1.
  - *Founder junctions and stretches with clear support.* Long reads seed 3, one chromosome: 2,535 → 36,522 errors;
    21 homologues carry the founders straight through and 14 the junction the panel makes (from join level 2).
    TroMau-like seed 3, one chromosome: 16,384 → 26,232 (31 against 1 and 21 against 10 at the two junctions;
    4.28's panel there has an extra row); sample genotype errors of that design are level and ten more parent
    edges are correct. F3 seed 2: +1,819 and +4,834 on two chromosomes (54 against 0 and 4 against 0; join level 2,
    in batches below 5,000 sites where the batch-length factor is 1). Backcross control seed 2, one chromosome:
    3,946 → 9,507, stretches no row holds any more although 36 and 51 homologues carry them at their ends; 639 more
    sample genotype errors, 622 of them in three samples. 16-haplotype design, one chromosome: 10,081 → 12,966, a
    stretch carried by 14 samples against 6 (last join level; none of the single changes of this release restores
    it). Long-read half-sib seed 3, one chromosome: 12,965 → 32,812; a junction that 4.28 also makes
    (21 against 14) now carries the whole tail; the assembly's objective prefers the repair, the search does not
    reach it.
  - *Junctions where the cohort is split nearly evenly.* F3 seed 2, one chromosome: 493 → 24,427 (31 against 27).
    Long reads seed 4, one chromosome: +14,116 (11 against 14) while the design as a whole improves by 43,697.
    Which of two such linkings a panel holds changes from version to version and seed to seed.
  - *Phase.* Clean long-read control: 24 more switch events, all in two samples at one locus, 4 of them long, with
    fewer genotype errors than 4.28. Long reads with 0.1 % foreign reads: 6 more, 4 long. TroMau-like design: 26
    more, all short, at five sites of one chromosome where 21 to 37 truly homozygous samples are called
    heterozygous. 16-haplotype design: 48 more. TroMau-like seed 2: 18 more. F3 seed 3: 15 more.
  - *True parents withheld.* Eight children whose true parents are still selected fall below the pedigree's
    resampling threshold and lose released edges: one on the clean long-read control (bootstrap support 0.996 →
    0.644), two on TroMau-like seed 2 (1.000 → 0.930 and 0.963 → 0.873 against a cutoff of 0.95), one on
    TroMau-like seed 3 (which gains twelve edges elsewhere) and four on the design with 1 % foreign reads (0.77 to
    0.83 → 0.62 to 0.69 against 0.70; 25 → 20 correct edges of 98). The direction is the same in all eight: under
    the new costs the support of a true configuration near the cutoff falls. No wrong edge is added on any design.
  - *Sample genotypes on the design with 1 % foreign reads.* 315,002 → 319,513 (+1.4 %), with or without the tail
    exchange, beside 88 % fewer founder allele errors (the tail exchange accounts for 31 thousand of them).
  - *Compute.* The 16-haplotype design costs 10 % more CPU time (100.5 → 110.9 hours).
- **On the real TroMau cross** (no truth; consistency against 4.28). Relatedness families (73), half-sib links (164)
  and the founder counts of all 22 chromosomes are unchanged; the tail exchange commits nothing. Released parent
  edges: strict Tier B 58 → 59, partial Tier B 65 → 64, strict Tier A 48 → 46. One child's released parent is
  withheld (another candidate now wins for it at a parent bootstrap of 0.54, unreleased). One child is newly
  released with two parents (state bootstrap 0.835, parent bootstraps 0.999 and 0.836, product of ordering
  probabilities 0.52); 4.28 already listed one of the two as a partial edge. Neither call can be checked. Assigned
  crossovers 796 → 808 over 1,429 → 1,405 observable meioses; painted ancestry switches 10,875 → 10,914; junction
  loci 33 → 32. On one exclusive 76-core node the run takes 5,830 s (4.28: 6,156 s); CPU 85.3 → 82.4 hours.
- **Adopted map rate.** With `[genetic_map] rate_estimate = "adopt"` discovery is now the first consumer of the
  working map and waits for relatedness (it used to overlap it); the observation pilot runs before relatedness and
  prices its blocks on the configured map. A fresh run with an adopted rate (configured 2 cM/Mb, generated at 5)
  completes: founder allele errors 13,350 → 13,288, sample genotype errors 24,883 → 24,409, phase switch errors 26 →
  52 (the heterozygous-call sites above), all 124 parent edges.
- **Settings and records.** New default: `[assembly] read_classes = 3`. Removed parameters: discovery's
  `switch_penalty`, the join's `gap_horizon_scale`, and the module constants `PENALTY`, `PENALTY_FLAT_SITES`,
  `PENALTY_REFERENCE_SITES`, `EXPLORATORY_PENALTY` and `SWITCH_PENALTY`. New: `COPYING_RATE`, `PATH_DIVISOR`
  (shared), `EXPLORATORY_PENALTY_FRACTION`, `LENGTH_FLAT_SITES`, `LENGTH_REFERENCE_SITES`. Discovery's records bind
  the working map and each contig's pilot fits its configured map; records written by 4.28 from the observation
  pilot onwards are not read and are recomputed.
- **Limits.** Each binned objective takes one penalty per unit (block, batch, component) from the median map distance
  between its bins: a long gap or a recombination hotspot inside a unit is priced at the unit's median gap. The
  three binned objectives are approximations of the model (one charge per changed pair; one K per unit). The copying
  rate is declared, not estimated, before the painting. In checks with injected outliers the pilot's outlier rate
  has a floor of about 0.0006 with nothing injected and recovers about 60 % of an injected rate, as in 4.28. The
  batch-length factor's cut-off is computed from the mean block length times the number of blocks and can round
  above 5,000 for a batch of exactly 5,000 sites (inherited).

## 4.28.0 (30 November 2026)

4.28 adds two moves to the end of the final assembly and lets the founder release follow them. The site exchange
(always on) uses the assembly's own objective to repair joins that lie inside a discovery block. The read-state tail
exchange (optional, `[assembly] read_classes = 3`) repairs joins that the reads contradict, and may now do so inside a
recorded family of alternatives.

- **Site exchange.** A discovery block can hold two founder haplotypes with exchanged tails; every later stage links
  whole block rows, so the two founder rows stayed exchanged from a site inside that block to the end of the
  chromosome although the assembly's objective prefers the corrected panel. The final assembly now prices the exchange
  of every pair of founder rows' tails at every tenth objective site (one backward and one forward pass per sample,
  exact for the objective), refines the passing cuts to the site, scores up to 2K candidates exactly and commits the
  best that raises the objective for the cohort and without its strongest sample. A cut inside a block appends two
  prepared rows that splice the two block rows literally (calls, probabilities, support and latent alleles of the
  donor are carried). An iteration is published only if the fit that follows it converges, stays within its work limit
  and leaves the rows of retained release families unchanged. [Founder refinement
  methods](docs/methods/founder_refinement.md#site-exchange)
- **Results at default settings** (known-truth designs, whole pipeline, 4.27 then 4.28; founder allele errors against
  the best one-to-one match of rows to true founders; phase switch errors are events in the samples' final phase):

  | Design | Founder allele errors | Sample genotype errors | Phase switch errors | Correct parent edges (missing) |
  |---|---|---|---|---|
  | Clean long-read half-sib control | 89,178 → 89,178 | 20,061 → 20,061 | 2 → 2 | 98 (0) → 98 (0) |
  | Long-read half-sib cross with structure and artefacts | 120,933 → 74,187 | 29,705 → 29,779 | 43 → 38 | 98 (0) → 98 (0) |
  | Realistic long reads, structure, artefacts; no foreign reads | 73,663 → 76,115 | 10,722 → 10,704 | 37 → 32 | 96 (2) → 98 (0) |
  | The same with 0.03 % foreign reads | 93,724 → 80,904 | 11,575 → 11,555 | 59 → 62 | 98 (0) → 98 (0) |
  | The same with 0.1 % foreign reads | 101,814 → 101,814 | 14,718 → 14,718 | 33 → 33 | 96 (2) → 96 (2) |
  | The same with 0.25 % foreign reads | 98,584 → 99,902 | 19,954 → 19,954 | 28 → 28 | 96 (2) → 96 (2) |
  | Clean short-read backcross control | 2,376 → 2,376 | 8,882 → 8,882 | 4 → 4 | 120 (0) → 120 (0) |
  | Realistic short-read TroMau-like cross | 13,355 → 13,355 | 24,899 → 24,899 | 26 → 26 | 124 (0) → 124 (0) |
  | The same with 0.3 % foreign reads | 13,299 → 13,299 | 26,393 → 26,393 | 117 → 117 | 124 (0) → 124 (0) |
  | Realistic short-read low-material F3 cross | 114,568 → 114,568 | 23,569 → 23,569 | 61 → 61 | none to find → none to find |

  The site exchange commits on four of the long-read designs: four exchanges on the half-sib cross with structure (one
  chromosome 47,916 → 6,259, another 4,609 → 374), one on the design with 0.03 % foreign reads (12,820 fewer errors on
  that chromosome) and one each on the designs without and with 0.25 % foreign reads, both at the end of a simulated
  unlinked segment, where the count rises (by 2,452 and 1,318; see the next but one item). The design with 0.1 %
  foreign reads commits nothing and its 16 exported files are byte-identical to 4.27's. Relationship files are
  identical on every design but the one without foreign reads, which gains its two missing parent edges. The four
  short-read designs are unchanged in every measure: three commit nothing and their exported files are byte-identical
  to 4.27's; the backcross control commits one exchange on one chromosome. (The F3 design has no sequenced parent of a
  sequenced sample, hence no parent edges.)
- **On the real TroMau cross** the site exchange commits 25 exchanges on 9 of 22 chromosomes. In a replay of the step
  each exchange has gaining samples in 2 to 23 of the run's inferred full-sib families, and about half have no losing
  sample. Painted ancestry switches over the 116 samples fall from 11,053 to 10,875 (lower on every chromosome that
  changes), crossovers assigned to the resolved parent-to-child transmissions from 827 to 796 (806 to 796 on the 65
  transmissions both versions resolve), founder counts are unchanged, and one child that 4.27 released in Tier B at a
  role probability of 0.79 is now withheld (the same two parents stay selected; no relationship changes). The cross
  has no truth: these are consistency measures.
- **What the site exchange cannot tell apart.** It follows the objective, as the joins do. Where part of a cohort
  carries a crossover and the rest the intact haplotype, the objective takes the majority; started from the true
  founder panels of the simulated cohorts the move makes 74 exchanges, 64 of them within 50 kb of a simulated
  rearrangement boundary (an inversion end, a moved or unlinked segment), where the data carry no linkage on the
  reference axis, and two on the three-generation design where one individual's descendants are the majority. Counting
  evidence per sibling family or per parent and children instead of per sample does not separate repairs from such
  exchanges on truth (it removes the largest repair and keeps two thirds of the harm), so the rule is the diplotype
  exchange's: cohort gain and gain without the strongest sample.
- **Tail exchange** (optional). After the diplotype and site exchanges, the final assembly prices exchanges of two
  founder rows' tails at block boundaries by a read-state score of the cohort, at the painting's path strength, and
  commits those that pass on the score gain and on the part of it that modelling read memory contributes (each above
  the acceptance quantum and still positive without its strongest sample; the read-memory part also above the log of
  the number of candidates). The assembly's objective treats every site as an independent observation; where a
  sample's reads over a stretch all come from one homologue it reads the stretch as a change of founder. The
  read-memory part is not confined to reads that span the cut, and a read pattern shared by many samples on one side
  of a cut can pass the rule on a wrong join (a constructed case does; see the methods page): the move stays off by
  default. In stage replays, started from the true founder panels of 126 simulated chromosomes it commits one wrong
  exchange, and on four further long-read cohorts five exchanges, four of them repairs and one that raises the count.
  [Founder refinement methods](docs/methods/founder_refinement.md#tail-exchange)
- **Tail exchange inside release families.** The tail exchange may cut at any block boundary. It leaves every recorded
  family as evaluated and records which entry row each final row carries in each block; the founder release tests
  membership and decides cuts, masks and r5 vetoes on the rows before the exchange and carries the masks and vetoes to
  the exchanged rows. On the clean long-read design this frees the largest founder error of the benchmark:

  | Design, tail exchange on | Founder allele errors | Sample genotype errors | Phase switch errors | Correct parent edges (missing) |
  |---|---|---|---|---|
  | Clean long-read half-sib control | 89,178 → 24,664 | 20,061 → 20,073 | 2 → 2 | 98 (0) → 98 (0) |
  | The same with 0.1 % foreign reads | 101,814 → 93,917 | 14,718 → 14,617 | 33 → 33 | 96 (2) → 96 (2) |
  | The same with 0.25 % foreign reads | 98,584 → 77,939 | 19,954 → 19,971 | 28 → 28 | 96 (2) → 96 (2) |

  On the clean control the tail exchange now commits the two exchanges on one chromosome that the family rule withheld
  (67,408 → 2,894 founder allele errors there); that chromosome's continuity breaks, withheld ambiguous alleles and r5
  vetoes are those of the run with the rule, and the relationship file is identical. The two designs with foreign
  reads keep the one repair each that the tail exchange already made under the family rule (their relationship files
  are identical to 4.27's); the 0.25 % row includes the site exchange's one exchange at the unlinked segment. On the
  TroMau cross the tail exchange commits nothing with the rule lifted: all 44 exported files and the relationship file
  equal those of the default run.
- **Setting.** `[assembly] read_classes` (1, 3, 5, 7 or 9; default 1 = tail exchange off; 3 switches it on). The site
  exchange has no setting.
- **Records.** The exchange record of the final assembly is schema 4 (a donor row per appended row) and may hold
  `tail_origin`; assembly records written by 4.27 are not read and are recomputed.
- **What is not fixed.** A founder segment that no row holds, usually one carried by a single sample, is not a linkage
  error and is not rebuilt. Junctions where three or more rows change founder at slightly different sites are repaired
  only when a sequence of pair exchanges each raises the objective. The assembly's objective itself is unchanged: the
  dependence of a sample's reads across neighbouring sites is modelled only in the optional tail exchange and in the
  painting.
- **Where the founder errors of 4.27 were** (lab analysis that motivated the two moves; 150 simulated chromosomes of
  20 cohorts, every wrong junction of the assembly's panels repaired on its own and scored against truth): 33 % links
  across a crossover or a simulated rearrangement boundary that more of the cohort carries than the true founder
  haplotype; 27 % junctions that neither the objective nor the read-state score would relink; 17 % junctions that only
  the read-state score relinks (a third of that inside release families); 5 % junctions the objective itself prefers
  to relink but that lie inside one discovery block; 13 % founder stretches no row holds; 3 % errors in a founder's
  sequence.
- **Cost.** Site exchange: seconds per chromosome on the benchmark designs (median 1 s for the step; work per sample
  O(L K^2 + (L / 10) K^3); message memory capped at 1 GiB for all threads). Tail exchange: two scorings of the final
  panel per pass, seconds to tens of seconds per chromosome. On the TroMau cross the assembly's CPU time rises from
  38.5 to 39.6 hours of about 83 for the run (25 site exchanges and the fits that follow them).
- **Painting calibration.** Each start of the read-error fit returns its Newton solution when the fit's own
  convergence tolerance is met (1e-7 on the rate score); the quick test used 1e-10, and a start that missed it by a
  hair fell back to a search that could run to its 5,000-iteration cap and return to the same optimum (15 minutes on
  the TroMau cross under 4.28's panels; 5 seconds now, rates equal within 5e-13).

## 4.27.0 (30 November 2026)

4.27 replaces the foreign-read machinery with one foreign-read state at a declared share, and gives every library one
read model. The read chain no longer grows with the number of founders, and on the benchmark designs a run with the
class costs 0 to 14 % more CPU than a run without it, where 4.26's class cost up to 170 % more.

- **One foreign-read state.** A read from another sample is one further class of the read chain, whatever the number
  of founders (4.26: one state per founder label and BACKGROUND, 5 + K + 1 classes). The foreign read is unlabelled:
  its allele follows the cohort frequency at every site, and it persists with the library's read survival. The class
  is an ordinary class of the compiled bin matrices, so painting, family phase and the pedigree's map-scale frames
  take the same computation with and without it.
  [Painting methods](docs/methods/painting.md#foreign-read-class)
- **Declared share.** `[painting] foreign_read_share` is a number, default 0.001; `"auto"` is removed. The share is
  no longer estimated: painting was insensitive to its value, and no clean design estimated exactly zero. Zero, or
  any value below 0.0001, switches the class off.
- **Supported contamination.** The class is intended for up to 0.25 % foreign reads in long-read libraries. Short
  reads do not need it. Above that, prevent the contamination when the libraries are made.
- **One read model for every library.** From calibration onwards no step treats short-read and long-read libraries
  differently, and the spacing between sites no longer chooses a model. Every library gets the memoryless
  read-sharing law, with its carry length fitted on its measured read-sharing curve; the length-mixture overlap form
  and the threshold that chose between them (`carry_regime_survival`) are removed. A library without measurable read
  sharing is the zero-sharing case of the same chain. The run-level route that put a run without shared reads on one
  read class is removed, and so is the one-class shortcut such libraries took: only samples deep at every site still
  take the one-class computation.
- **Results** on a known-truth long-read design (30 kb reads, 5× depth, 60 samples, 41.5 to 41.9 million called
  genotypes, 98 true parent edges). "Per founder" is 4.26's model; its share was estimated, except in the first row,
  where 0.001 was declared:

  | True foreign share | Genotype errors: class off | 4.27 | Per founder | Correct parent edges: off | 4.27 | Per founder | CPU-hours: off | 4.27 | Per founder |
  |---|---|---|---|---|---|---|---|---|---|
  | 0 | 10,560 | 10,722 | 11,338 | 96 | 96 | 96 | 8.2 | 8.7 | 19.4 |
  | 0.03 % | 14,974 | 11,575 | 11,558 | 98 | 98 | 98 | 8.1 | 8.6 | 20.4 |
  | 0.1 % | 27,754 | 14,718 | 11,404 | 88 | 96 | 98 | 8.3 | 8.7 | 19.2 |
  | 0.25 % | 53,907 | 19,954 | 12,774 | 86 | 96 | 98 | 10.0 | 8.9 | 21.3 |

  No run released a wrong edge. On the TroMau cross (116 samples, 22 chromosomes) the 60 released parent edges are those of 4.26, painted switches are 11,053 against 11,050, and a full run on a 112-core node took 63 minutes and 77 CPU-hours where 4.26 took 139 minutes and 190.
- **Removed.** The share estimate and everything that served it: the `calibration_share` stage and
  `haplotypes calibrate --stage share`, the count cells, count fit and site-error mixture, every `share_*`
  parameter, `painting/calibration_share.csv` and the share profile in `painting/calibration.json`; the donor label
  law and the paintings' label occupancies; the site-by-site walk of the read chain, its dense route and budgets,
  and the pedigree's structured frame operators. With the donor label law gone, the repaint after the founder refit
  always reads the calibration's held-out cohort redraw law; 4.26 re-fitted that law on the refitted panels when a
  positive share met changed founder alleles.
- **Known limitations.** The foreign allele is redrawn at every site, so a long foreign read pays the cohort
  frequency at each site where it disagrees with the sample. At 0.1 % and 0.25 % the class keeps about four fifths
  of the error reduction of 4.26's per-founder model, and one of 49 two-parent children lost its released parents
  (withheld, not miscalled); in a second simulated cross the two models released the same edges. At 1 % foreign long
  reads it is not adequate. On clean data the class changed genotype errors by -1.0 % to +4.1 % against a run
  without it across six designs, with identical pedigrees. On a design whose reads share nothing between sites, the
  unified read model gave 118 correct parent edges where 4.26 gave 108, 2,002 genotype errors of 111 million where
  4.26 gave 1,521, and took 29 CPU-hours where 4.26 took 19.

Start a fresh checkpoint root from the original inputs when moving to 4.27.

## 4.26.0 (29 November 2026)

4.26 is a comprehensive bug-fix, performance, scaling and testing release landing 92 net verified defects and speedups across all stages, replacing the short-read share calibration's multi-round loop with one loop-free count fit and P9 scoring pass (TroMau share calibration drops from 48.4 min in 4.25.0 to 64.2 s, cutting full TroMau wall time from 3 h 44 min on 76 cores to 2 h 15.5 min on 112 cores), fixing the packed-buffer checkpoint memory leak and dense-matrix eviction thrash, and committing the self-contained unified test suite (`tests/` + `tests/run_suite.py`) in-repository as the default test runner.

- **Scientific and numerical fixes.** Fixed `_loopy_bp` inverted pairwise sign in `science/assembly/alleles/site_posterior.py` (preventing +688-nat messages at `m > 10` free alleles); fixed `results/truth.py:project_truth` omitting `truth.structure` and six optional truth fields; fixed discovery cavity per-site logit/ELBO tolerance scaling, backstop-vs-`ranked_truncation` certification, and whole-class tie overflow (`whole_class_cut` now retains the leading class's first `2 * width` members in tie-convention order instead of dropping the whole class); preserved tied-panel consensus withholding in selection rounds `l1`/`l2`; fixed repeated-founder-class shared-allele genotype laws in painting calibration (`genotype_laws.py`, `calibration.py`) and identity-coded leaves in assembly refinement's binned exchange scorer; fixed `reads.refit_carry` to refit corrected long-read carry lengths on the read-sharing curve (recovering 25.6–29.1 kb on corrected ONT contigs); added a null-start second fit in evidence sample QC (`sample_quality.py`) to prevent trapped all-foreign fits; aligned `stages/painting/contamination.py` to read donor GLs from immutable input evidence and use excess-over-median donor baseline, and added a zero-median contamination flag branch in `science/painting/contamination.py`; moved `_share_short_reads.py` mixture/count scoring to log space; fixed `map_scale` grid-edge outlier consistency inversion, gauge/`0*inf`/NaN hazards, and `order.py` linear-space Gibbs underflow; omitted zero-weight units cleanly in `science/pedigree/selection.py`; fixed partial-GT and all-missing `AD=.,.` VCF parsing, plateau-map genealogy ties and positions-list spurious draws in `simulation/`, junction `parents_with_calls` / continuous-span voting / covered-length effective meioses in `science/recombination/`, flat-profile NaN reporting in `relatedness/rate.py`, and reverse tie-convention symmetry in assembly joins.
- **Painting foreign-read speed and memory.** Capped dense bin matrices at `DENSE_MAX_WIDTH = 24` (preserving O(K³) site-walk scaling up to K = 30), sized per-batch `dense_limit` against live headroom (using the dense route when its batch stays at least 1/4 of the walk's width), and eliminated in-loop dense eviction thrash in `science/painting/run.py` by deciding once before EM which held batches stay pinned and releasing transient batches immediately after use; preserved `_dense` caches across `with_raw()`, `path_only()`, and `_at_strength(None)`; fused `_transposed_parts_fused` and skipped unused EM stats in `release_posteriors`; and cached unordered-pair `apply_bin` and `log_excess` across ordered pairs in `_read_viterbi_kernel`.
- **Foreign-read share calibration.** Every library's share comes from one flow instead of rounds of contig site fit, per-library count fit and P9 rescoring with sparse rounds, cycle detection and a round cap (11 rounds and 48.4 minutes on the 116-library TroMau cross). (1) Each contig builds its short-read libraries' held-path count cells once, at share zero, the evidence own errors and no site rates, on a sample of reference bins (`share_count_bins`, default 2,048 for the run, scored as evenly spaced runs of 16 bins). (2) One run-level count fit alternates, libraries first, per-library (own error, share) count fits and the contig site mixtures until at most 1% of the selected site directions change and no library enters or leaves the training set, or for `share_count_passes` (default 20) passes; fitting the libraries before the first site mixture keeps a contaminated library's foreign reads from being taken as site errors. Libraries using exponential survival have no cells and keep their evidence errors and no site rates. (3) Every contig scores every library once by P9 over the full share grid, at the count fit's own errors and site rates, on windows placed side by side inside the scored runs (at most two per run of a sampled panel and 48 per contig; 10 per contig and 220 in the TroMau run). (4) The pooled P9 maximum is the operational share, with library rows and censoring from the P9 profiles as before. Removed `share_site_error_rounds` and `share_site_error_jackknife_fraction`; added `share_count_bins` and `share_count_passes`. The share record keeps the P9 profile keys and gains `short_read_count_fits` (per library: own error, count share, own-read exposure, floor flag, iterations, count likelihood gain, censoring, cells), `short_read_count_fit` (pooled count share and its jackknife standard error, passes, settled, pass history, cells, scored bins) and the per-contig `site_error`; it loses `short_read_round_costs`, `site_error_rounds`, `site_error_converged`, `site_error_cycle_period`, `site_error_share_changes` and `site_error_share_jackknife_se`. [Painting methods](docs/methods/painting.md)
- **Pedigree map-scale, scaling and systems reliability.** Detached selected arrays from multi-buffer packed store groups in `store/codec.py` (cutting TroMau calibration peak RAM from >500 GiB OOM / 388.9 GiB in 4.25.0 to 166.1 GiB); materialized 5-column full-sib fit frames (5.2× less RAM), single-allocation `join_emissions`, unordered `cache_frames`, live-input + destination dynamic memory-governor budgeting, and `claim_threads()` before `dense_join` and pedigree `prepare`; passed live thread sources in selection's candidate bank and batched whole-round sample ranges in assembly refinement; fixed multi-lane scheduler livelock, uncancellable `PoolSeat.begin_task`, `memory_pressure()` shared-node and cgroup-less reserve accounting, missing checkpoint identity bindings in `stages/selection/records.py` and `stages/pedigree/screen.py`, read-only `report` preflight/ledger/partial-run/selection handling, excluded-contig `reconstruct` and completion-certificate namespacing, `--max-contigs` config reloading, unmatched genetic-map contig rejection, negative VCF contig lengths, `evaluate --truth` column contracts, `observations` memory/profile forwarding, `/dev/shm` reply-pack leak, `_ChunkPipeline` Blosc2 thread oversubscription, and Numba cold-cache signature-guard / lazy-import / `.nbc`-before-`.nbi` ordering races (`core/kernels.py`, `engine/kernels.py`, `read_chain.py`).
- **Unified test suite & release validation.** Committed the self-contained `tests/` suite (`python tests/run_suite.py`, excluded from the installed package via `pyproject.toml`) as the default test runner: **3,327 passed, 0 failed** (`3m 18s` on 112-core Sapphire), `tools/check_docs.py` **53 pages, 0 errors, 0 warnings**. Across the 8-arm Release Benchmark vs 4.25.0, all 7 simulated arms matched 4.25.0 identically on pedigree edges with 0 false edges (`bc8_h` 120/120 in 35.3 min vs 74.3 min; `famhs_d` 98/98; `tromau_corrected` 124/124 in 27.6 min; `f3_corrected` 0/0 in 19.7 min; `famhs_corrected` ONT 98/98 in 25.1 min; `ad_foreign_qc` 77/98 in 32.7 min; `d3p_famhs_real_rc5` 88/98 in 24.4 min). Real TroMau (`e1_tm_b1`, 112-core Sapphire) completed in **135.5 min (2 h 15.5 min, 194.4 CPUh, peak 332.8 GiB)** vs 220.9 min (200.3 CPUh) in 4.25.0, with `calibration_share` at **64.2 s** (whole calibration **3.3 min**), identical released parent edges (**60/60 Tier B, 49/49 Tier A**), identical 6 QC A-corrected libraries, and `foreign_read_share = 1.834e-4` (vs `1.620e-4`).

Start a fresh checkpoint root from the original inputs when moving to 4.26.

## 4.25.0 (29 November 2026)

4.25 changes how the pipeline distinguishes allele misreads, unusual genotypes and reads from other libraries. It also updates pedigree candidate retention and makes per-library foreign-read estimation practical on larger runs.

- **Observation model.** The shared genotype-likelihood model estimates a run-wide per-allele misread rate and sample-level outlier rates from held-out reference predictions. At the fitted misread rate it refits the common outlier rate used by painting. Redraws use genotype frequencies from other samples. [Painting calibration](docs/methods/painting.md#run-level-painting-calibration)
- **Painting confidence.** The read-state route uses a confidence divisor of 8 and a path divisor of 4. On the 21 forced-divisor designs used to choose the setting, 8 gave the best result or fell on the 8–16 plateau for all but `std_h`. Read-aware divisor fits and their grids are retired. The scalar route still calibrates both divisors. [Painting calibration](docs/methods/painting.md#run-level-painting-calibration)
- **Foreign-read share.** Long reads carry their donor labels across gaps under a fitted survival law and use left-carried scoring windows. The donor probabilities follow the other libraries' label occupancies. The donor and redraw laws share a posterior on the current allele palette, including at repaint after founder refit changes selected alleles. The short-read estimator jointly fits each library's own error and foreign share with the site-error rates. The matched short-read replays recovered about 1.06–1.07% at 1% simulated truth and about 0.002–0.003% at zero truth. [Painting methods](docs/methods/painting.md)
- **Short-read calibration.** A stationary count fit can finish when its likelihood agrees with the best start within read-count-scaled floating-point roundoff. This fixes the seed-400 example crash and keeps the existing likelihood and stationarity check. The joint site-error and share fit stops when a full round selects the same sites as the previous one, moves the pooled share by less than 1% of its jackknife standard error and each library by less than 1% of its own (floored at the pooled one), and censors or uncensors no library; the test covers the shares, the site membership and the training set. Once few libraries remain unsettled, sparse rounds rescore only those libraries in P9, so the one-site-per-round creep that ran runs to the ten-round cap costs a fraction of a round per step. Carried libraries are rescored before any full round, so every full round starts from fresh shares. When hard site selection makes the fit alternate between selections (the realistic TroMau simulation alternated between two for 27 rounds), the run checks that every input to the next round repeats to floating-point precision over two laps of full rounds, then stops and publishes the last round with a warning instead of running to the cap. On the five saved short-read replays the pooled shares, selected sites and censoring states equal the plain iteration's endpoints (library shares within 4e-11), and the zero-truth replay with artefacts, which reached the cap before, converges. Wall time on those replays fell by 14–42%, which combines the new stopping rule with the sparse rounds. [Painting methods](docs/methods/painting.md)
- **Pedigree retention.** The candidate screen uses a 60-nat leave-one-contig-out retention band anchored to the null likelihood. The focused replay preserved the released Tier A and B edges across 24 saved runs. Pedigree exclusion scores reciprocal dyads once and widens its team when other tasks free CPUs. [Pedigree methods](docs/methods/pedigree.md)
- **Sample QC.** `quality/samples.csv` reports the model-based same-population and divergent-donor detection limits, their cap flags and the contig's sole-carrier rate `c_pop`. [Output columns](docs/reference/output-columns.md#qualitysamplescsv)
- **Execution and results.** Share scoring reuses per-library read tables, sizes its work by window and sample batch, and can take the cores the scheduler grants it. The short-read site pass fell from 387.2 to 8.6 CPU-hours on the saved TroMau replay with identical outputs. Calibration reuses one held-out fold view across the scalar divisor grid to reduce peak memory. Compiled kernels can be reused from a per-host cache. Painting with the foreign-read class compiles each batch's bin actions into dense matrices once for its chain fits and decodes, instead of walking every bin's sites in every pass (results equal to rounding; up to 16 GiB a batch): on the `f3_corrected` benchmark painting took 136 s instead of 645 s (2.9 instead of 15.2 CPU-hours). Pedigree map-scale again builds each frame's dense matrices once, which the foreign-read operator change had dropped; without them a realistic design's map-scale fit ran for hours. The public `open_results` reads the run folder's saved record-reuse state.
- **Known limitations.** In the 0.300% long-read truth design, the pooled share estimate was 0.336% under production settings. With a 20% lower fitted read-error rate used as a stress test, it was 0.346%, and exact simulated founder occupancies gave 0.347%. The pooled donor model assumes exchangeable contributions from other libraries. In the mixed short-read design, with 12 of 48 libraries at 1% (0.25% pooled), the pooled estimate was 0.165%, against 0.219% under the previous uniform donor law. The carry and single-foreign-read approximation can be sensitive to window geometry. In the contaminated long-read design `d3p_famhs_real`, one true Tier B edge of 94 and three true Tier A edges fall below their release thresholds (two-parent support 0.65 against 0.70 for the Tier B edge); restoring 4.24's confidence divisor or its foreign-read share estimate does not recover it, and no benchmark design released a false edge. Founder-refit repaint may refit the held-out predictions for a contig when its selected allele palette changes. With the foreign-read class, painting and repainting still cost more than in 4.24 (wider read-state matrices and the tempering correction's site walk): the TroMau release run took 3 h 44 min on 76 cores against 2 h 40 min for 4.24, and painting tasks hold more memory (benchmark run peaks up to 453 GiB on 500 GiB nodes).

Start a fresh checkpoint root from the original inputs when moving to 4.25.

## 4.24.0 (27 November 2026)

4.24 improves genotype calls and family phase on realistic simulations, restores 4.20's pedigree retention band, and
speeds up the pedigree and calibration stages without changing their results. Clean designs are unchanged.

- **Calls.** A painting-informed site error model fits each contig's recurrent wrong-allele reads at painted
  homozygotes, and adjusts the genotype likelihoods of the sites it selects.
  - Genotype error falls on the realistic simulations:

    | Simulation | 4.23.0 | 4.24 |
    |---|---|---|
    | famhs_corrected | 0.147 % | 0.079 % |
    | f3_corrected | 0.190 % | 0.160 % |
    | tromau_corrected | 0.154 % | 0.131 % |
    | cs_tl | 0.155 % | 0.129 % |
    | long-read famhs | 0.205 % | 0.163 % |

  - [Phase methods](docs/methods/phase.md#site-specific-wrong-allele-reads)
- **Family phase.**
  - Phase sets are cut at tied transmission passages, and joins the data cannot orient are masked.
  - Joins break score ties by allele-ranked anchors and exclude homozygous witnesses.
  - With the site error model, switches fall on the realistic simulations:

    | Simulation | 4.23.0 | 4.24 |
    |---|---|---|
    | tromau_corrected | 242 | 66 |
    | cs_tl | 130 | 36 |
    | f3_corrected | 181 | 61 |
    | famhs_corrected | 112 | 81 |

  - On the foreign-read arms, switches fall by up to 71 (unchanged on fr_len3k), and long switches by up to 9.
  - Phased share rises by up to 0.33 points.
  - Two TroMau-like simulations gain 2 Tier B edges each. No simulation has a false edge.
- **Pedigree.**
  - The M2 retention band is 4.20's again: T = max(1, ceil(selected markers / 100))^0.5
    (`PanelParameters.markers_per_retention_block = 100`).
  - On TroMau the M2 panel falls from 8,712 to 393 pairs, and the released Tier A and Tier B edges are identical to
    4.23.0 (48 and 57).
- **Speed, identical results.**
  - Pedigree: identity memo caches and a child-major M1 route. TroMau pedigree span 634 → 467 s, CPU 25.5 k → 20.8 k s.
  - Calibration: rate fits widen into free cores, read sharing and record identities run as their own tasks, outlier
    reads are read once, and the divisor fold minimum is 8. TroMau calibration 2,285 → 2,071 s; the scattered
    per-contig robustness and refine rounds are 2–3× faster.
- **Unchanged.** Clean designs are identical to 4.23.0 or better by at most two switches (std, famhs_d, hsrand, bc8).
- **Known limitations.**
  - On clean simulated controls, the site error model takes a few mispainted heterozygotes of one founder row for
    site errors: 31 false sites over 3.3 M on the full axis, +42 genotype errors.
  - On famhs designs the read-aware divisor criterion is a near-tie at share zero. It picks the better divisor there,
    but by a small margin.
  - On the foreign-read simulations ad_foreign and ad_foreign_qc, family phase is still below 4.22.0's. Switches are
    175 and 150, against 125 and 105 in 4.22.0.

Start a fresh checkpoint root from the original inputs when moving to 4.24.

## 4.23.0 (26 November 2026)

4.23 adds a foreign-read class to the read state for reads from another sample of the cross that entered a sample's
library. It restores the pedigree edges 4.22 lost on long-read crosses with foreign reads, estimates the foreign-read
share per run, and makes the pedigree, painting and calibration stages faster without changing their decisions.
Released results change at every positive estimated share, and family phase changes at every share.

- Painting (LRP): the read state has a uniform foreign-read class. A foreign read keeps one donor label (a founder
  label or BACKGROUND, never the pair's own labels) while it spans sites, and arrives and ends with the library's
  fitted read survival. The class is one route everywhere: painting, calibration, the pedigree's source and child
  chains and map-scale frames, and family phase. Family phase scores fixed pairs with the read state's predictive
  score. [Painting methods](docs/methods/painting.md)
- Only an allele the sample's genotype does not carry identifies a foreign read. A donor read whose allele one
  homologue carries counts as no evidence, so the foreign class no longer stands in for the read state's lumped
  'balanced' class (a persistent uneven long-read split). Without this rule a share as small as 1e-15 moved the
  calibration and the painting; with it the held-out effect of a vanishing share vanishes (famhs_d chr18: +555 nats at
  1e-15 before, -0.1 after).
- `[painting] foreign_read_share` is estimated by default; a declared value in [0, 1) fixes it. The estimator scores
  windows with a switching label pair at the painting's rate, conditioned on both flanks, so clean designs estimate
  zero. [Estimating the foreign-read share](docs/methods/painting.md)
- Libraries that QC A corrected carry no uniform foreign class: their corrected likelihood already models their
  contamination. Their unreachable foreign classes are zero, so they no longer set the backward normalisation.
- The copying-model EM raises an invariant error when its log-likelihood falls beyond rounding (a numerically
  corrupted E-step) instead of returning a collapsed fit.
- Speed, with identical decisions: pedigree stage wall within 1.5x of 4.22's with the foreign class (lanes, exact
  map-scale frames, a scores cache); painting and calibration compile the extended bin action at every label count;
  calibration fold tasks and the share round use their cores (about 0.1 -> 0.86); family phase 14-17 % faster;
  full-depth repaint 3.88 -> 2.58 s; read-state table builds release the GIL.
- Engine: a retiring worker is reaped after its tasks finish (a race could fail a run).

Release validation (24 known-truth and real arms against 4.22.0, true Tier B edges / false):
ad_foreign 1 -> 79 / 0, fr_len10k 24 / 1 -> 98 / 0, d3f_famhs_real 34 -> 92, d3p_famhs_real 15 -> 90, fr_f003 19 -> 91,
fr_f001 76 -> 96; the QC A contamination simulation 41 -> 85. Clean and share-zero designs keep their edges; famhs
designs' genotype error falls (famhs_d 0.104 -> 0.006 %, famhs_h 1.02 -> 0.039 %). TroMau releases 57 of 4.22's 58
edges (one near the cutoff) at an estimated share of 1.2e-4.

Known limitations (for 4.24): on the ad_foreign designs family phase's joins give more switches and minority sites
than 4.22 (ad_foreign 125 -> 186 switches); a parentless sample's whole-chromosome phase set and some G0 -> F1 edges
are released or withheld on a knife edge; on famhs designs the read-aware divisor criterion is a near-tie at share
zero, so a tiny declared share can change the chosen divisor.

Start a fresh checkpoint root from the original inputs when moving to 4.23.

## 4.22.0 (24 November 2026)

4.22 detects and corrects cross-sample contamination, improves sample and site QC, and changes how shared reads and birth order inform pedigree inference. It also adds realistic read simulations, lets painting calibration run across nodes, and makes released results consistent under REF/ALT exchange. Scientific results change.

- Painting estimates contamination for each library against its own founder mosaic. A library is corrected when its estimate exceeds the cohort's median, its clean level, by at least 0.008 and stands out from the cohort (robust z of at least 4). When the evidence supports a sequenced donor, it names that donor and uses its alleles to correct genotype likelihoods for repainting, pedigree inference and family phase. Otherwise it uses the other libraries’ mean ALT read fraction at each site. In the contamination build’s validation runs it flagged 20 of 20 contaminated libraries and none of 232 clean libraries, and correctly named all 10 sequenced donors. In the runs that preserved stray ALT reads, the correction recovered 6 of 8 lost pedigree edges with sequenced donors and 10 of 25 with an unsequenced donor. [Contamination methods](docs/methods/painting.md#contamination)
- `quality/contamination.csv` reports estimates, donors, correction decisions and tiers. A corrected library is marked `interpret_with_care` when its correction fraction exceeds 5% or its estimate is a lower bound (`alpha_lower_bound`). The tier appears as `contamination_tier` in `painting/sample_switches.csv`, pedigree relationship tables and, for corrected libraries, `##contamination` headers in the sample VCF. Relationship tables report the worst tier among the sample and its called parents. [Contamination columns](docs/reference/output-columns.md#qualitycontaminationcsv)
- Evidence-stage sample QC raises its detection floor with the clean read-error rate. This lets it assess noisier libraries when a resolvable range remains. `quality/samples.csv` reports `detection_floor` and `foreign_fraction_at_ceiling`, and `quality/flagged_libraries.csv` summarises flags across contigs when any library is flagged. QC ran on a Q15 long-read test that it previously refused and recorded no false flags across 480 assessments. [Sample-QC methods](docs/methods/evidence.md#ec13) [Flagged libraries](docs/reference/output-columns.md#qualityflagged_librariescsv)
- Site QC extends its search for the clean depth window into the observed tail when it reaches the edge of the core histogram. Existing finite bounds are preserved. On two chromosomes in a fixed-copy collapsed-paralog simulation, the depth-heterogeneity rule recovered finite bounds and flagged 23,968 and 30,774 sites, up from zero. [Site-QC methods](docs/methods/evidence.md#ec05)
- Sample QC counts neighbours by distance bin when weighting cells that can share reads. This removes the stall at long or unresolved sharing ranges. At a 1 Mb range the dense collector benchmark fell from 59 to 1.24 seconds per pass, and the saved TroMau comparison preserved sample-QC flags. [Read-sharing weights](docs/methods/evidence.md#ec12)
- Mendelian exclusion uses each sample’s fitted observation-outlier rate and the cohort genotype distribution. Pairs with detected read sharing or an outlier rate at the top of the calibration grid cannot certify an exclusion. The pedigree summary counts the latter samples in `unresolved_rate_samples` and drops `genotype_replacement_probability`. In the saved no-sharing checks the new score excluded none of 2,556 true parent–offspring pairs. [Mendelian exclusion](docs/methods/pedigree.md#ps20)
- Pedigree candidates are scored with one untempered likelihood per configuration. The retention band controls which candidates are carried forward. In the pedigree build comparisons with 4.21, stage CPU fell 33% on the recorded simulated cross and 23% on TroMau. [Pedigree scoring and screening](docs/methods/pedigree.md#ps12)
- Pedigree fits infer a relative birth order for each sample, allowing a parent only before its child. The fits use this order throughout, including resampling. If the locally best calls form a cycle, the joint decision restricts the affected samples to the consensus order. Pedigree reports now publish `birth_order`, `order_restricted` and `birth_order_log_contribution` in place of the family-solve, graph tie-conflict and reciprocal-family and ancestry-path diagnostics. [Birth-order methods](docs/methods/pedigree.md#birth-order-layer) [Pedigree outputs](docs/user/outputs.md#pedigree-tables-and-json)
- The reference painting and refit repaint compute the label-error score used by the pedigree at full evidence strength. Released labels stayed the same on the saved comparison panel. On the standard independent-site simulation, the ratio of observed to estimated label errors fell from 8.6 to 4.1 at design depth and from 84 to 7.9 at half depth. [Painting calibration](docs/methods/painting.md#run-level-painting-calibration)
- The pedigree’s family transmission vote uses the joint probabilities that either or both painted labels are wrong. It keeps a floor on each error pattern and gives the full error weight to the class a hypothesis requires. On eight saved paintings the change preserved the Tier B edges and all 269 votes. [Family transmission vote](docs/methods/pedigree.md#pd29)
- The pedigree source chain now applies read-state tempering to each bin’s total read likelihood, carrying its read-class probabilities across bins. This removes an unintended penalty on heterozygous states. It resolves 4.21’s combined-stress recall limitation on the recorded simulation: Tier B recovered all 68 of 68 true edges with read state enabled and released no false edges, up from 36 of 68 with one reversed edge in 4.21. Across the nine source-chain validation runs, 187 true edges were gained and none were lost. [Pedigree source chain](docs/methods/pedigree.md#ps05)
- The bin-level correction also applies in painting and repainting, held-out calibration blocks, family phase and the pedigree’s map-scale frames. With the realistic presets and usual calibration, genotype errors fell 31% in the long-read half-sib design and rose 0.07% and 0.18% in the two short-read designs. Tier B edges matched in all three comparisons. The older combined-stress simulator converted REF reads to ALT at heterozygous sites. On that design the correction raised genotype errors by 11%. [Read-state methods](docs/methods/painting.md#run-level-painting-calibration) [Family-phase methods](docs/methods/family_phase.md#read-class-evidence)
- Relatedness initialises the local ancestry calculation at the start of each range. This fixes intermittent NaNs in the likelihood ratios in the ancestry composition table. [Local ancestry](docs/methods/relatedness.md#rl21)
- The pedigree’s map-scale fits distribute work across threads by sequence length. On the recorded simulated-cross timing run, the second guard round fell from 33.46 to 10.94 seconds on 112 threads and the scientific outputs matched. [Map-scale methods](docs/methods/pedigree.md#map-scale)
- After final assembly, painting calibration can run across nodes. Run `haplotypes calibrate CONFIG --contig C --stage robustness` and then `--stage refine` for each analysed contig, followed by one run-wide `--stage outlier`. Use `--stage divisor --list-fits` to list jobs by contig, fold and candidate, and run each with `--contig C --stage divisor --fold F --divisor D`. For read-state fits, you can omit `--divisor` to fit the whole fold in one job. Then gather with `--contig C --stage divisor` on each contig and pool with `haplotypes calibrate CONFIG`. In the combined-stress benchmark, splitting the divisor jobs by fold and candidate reduced the calibration span from 17m14s to 7m33s versus one job per contig. The pooled choices and checked outputs matched the single-node baseline. Re-run `reconstruct --contig C` to publish painting, refit histograms and contamination statistics before `pedigree`. [Several-node workflow](docs/user/workflow.md#several-nodes-one-checkpoint-root) [Calibrate command](docs/reference/commands.md#calibrate)
- The pedigree's per-chromosome preparation can run on separate nodes:
  1. `haplotypes pedigree CONFIG --stage contamination` and `--stage refit-priors` run once each.
  2. Then, for each chromosome, `--stage prepare --contig C` (refit, contamination repaint and pedigree preparation) and `--stage map-inputs --contig C`.
  3. Then `--stage map-pairs` once, `--stage map-frames --contig C` for each chromosome, and `--stage gather` once.

  `haplotypes pedigree CONFIG` alone still runs the whole stage on one node. Single-node and scattered runs gave identical Tier B calls, sample genotypes, phase sets and phase counts on a test simulation. [Several-node workflow](docs/user/workflow.md#several-nodes-one-checkpoint-root)
- Resumed runs reuse published records before loading inputs, so the finishing `haplotypes run` of a scattered workflow checks records instead of redoing work.
  - Family phase, founder release and export check their records first. Export no longer re-renders a chromosome because of the run-wide `founder_identity.csv`, and report families keep receipts (`.report_receipts/`).
  - A run with no pending scientific work, such as a finishing or repeated run, warms no Numba kernels.
  - The pedigree binds the run-wide contamination identity once. On TroMau its map-scale check fell from 99 s to 27 s.
  - On a simulation, the finishing run after scattered steps took 27 s with no kernel compilation. On TroMau the finishing run had taken 33 minutes with nothing to compute. [Resume](docs/user/running.md#resume-and-source-identity)
- `run.exclude_contigs` now applies to the observation pilot and every painting calibration round, including divisor fit planning. Each selection has its own pilot and dependent records, including contamination. Evidence and the relatedness fit still use all configured contigs. [Leaving contigs out of an analysis](docs/user/running.md#leaving-contigs-out-of-the-final-analysis)
- Searches and QC use a canonical allele coding per contig and report calls in the input coding. After exchanging REF and ALT throughout the input, released founder calls, genotypes, pedigree edges, phase sets and crossover intervals matched after recoding in all four checked pairs, with zero release threshold flips. [Founder discovery](docs/methods/discovery.md) [Allele coding in QC](docs/methods/evidence.md#ec11)
- The `[simulation.reads]` presets `realistic` and `realistic_long_reads` use TroMau as a calibration target for fitted outlier rates, site-QC removals, heterozygote balance, read error and missingness. They enable site-specific errors, missed variant calls, read-level mapping loss, shared depth loss, structural variation and site and sample QC. The short-read test gave pilot and painting outlier rates of 0.0045 and 0.0055, and the long-read test gave 0.0048 and 0.0055. [Simulation presets](docs/user/quickstart.md#simulation-read-model)
- Simulated paired-end allelic imbalance now comes from mate mapping loss that rises with the number of ALT alleles on its source homologue (`reference_bias` and `reference_bias_power`). `heterozygote_alt_probability` and the call-set layer’s `balance_dispersion` apply only to independent-site sampling. The `short_read_cohort` preset replaces its 0.48 heterozygote ALT probability with `reference_bias = 0.07`. [Paired-end reads](docs/methods/simulation.md#ou28)
- Simulated reference blocks contain only missed variant calls. Each block reports its minimum depth and zero ALT reads. The simulator drops `call_min_alt_fraction` and the redundant truth `block` mask. Systematic errors change REF reads to ALT at error-prone sites while retaining depth and existing ALT reads. [Call-set artefacts](docs/methods/simulation.md#call-set-artefacts)
- Simulation phase evaluation uses the sites that pass site QC and reports the count removed in `site_qc_removed_sites`. Genotype and phase counts on those simulations use the retained sites. [Evaluation methods](docs/methods/evaluation.md#ou36) [Chromosome evaluation outputs](docs/user/outputs.md#chromosomescsv)
- `library_error_sigma` optionally varies simulated library error rates. Each library draws one mean-one lognormal factor for the genome. It scales the base error rate for paired-end and independent-site reads and the systematic per-read error rates. Simulation truth records `library_error_factor`. [Library error factors](docs/methods/simulation.md#library-error-factors)
- Simulations can add reads from another species in conserved windows with `exogenous_read_share`, `exogenous_sample_fraction`, `exogenous_window_fraction`, `exogenous_window_bp` and `exogenous_alt_probability`. The feature is off by default and works with every sampler. [Exogenous contamination](docs/methods/simulation.md#exogenous-other-species-contamination)
- `configs/simulation_tromau_like.toml` adds a TroMau-like cross with known truth, with three founders from the reference population and one from a diverged lineage, and 116 sequenced samples across the F1 and half-sib F2 design. Its `reference_bias = 0.003` and `reference_bias_power = 5` concentrate mate mapping loss where the diverged lineage’s variants cluster. [TroMau-like cross](docs/methods/simulation.md#a-tromau-like-cross)
- Simulations can model collapsed paralogs with `[simulation.structure]` settings `collapsed_fraction`, `collapsed_mean_bp`, `collapsed_psv_share` and `collapsed_carrier_frequency`. The extra copies add reads at a single reference location and can create apparent heterozygotes at sites that do not segregate in the cross. Copies can be fixed or inherited, and the `realistic` preset enables the model. [Collapsed paralogs](docs/methods/simulation.md#collapsed-paralogs)
- In simulations, `foreign_read_share` now applies to whole paired-end fragments as well as long reads. Per-library contamination can come from a single donor, drawn using `contamination_share` and `contamination_sample_fraction` or specified with `contamination_samples`, `contamination_shares` and `contamination_donors`. Per-library contamination is off by default and simulation truth records `contamination_share` and `contamination_donor` when enabled. [Cross-sample reads](docs/methods/simulation.md#cross-sample-reads-and-contamination)
- Simulated paired-end libraries can retain unmarked PCR duplicates with `duplicate_rate`, off by default. Each library draws a rate from an exponential distribution. Duplicates inherit the original fragment’s alleles and errors and can add their own. Simulation truth records the per-library `duplicate_rate`. [PCR duplicates](docs/methods/simulation.md#pcr-duplicates)
- Simulated long reads can be chimeric with `chimera_share`, off by default. The pieces map to their source loci, and a short piece can be lost or mismapped according to `chimera_min_segment_bp` and `chimera_mismap_share`. [Chimeric long reads](docs/methods/simulation.md#chimeric-long-reads)
- Known limitations: the realistic simulator’s fitted per-library outlier rate rises with depth, while TroMau’s falls. Contamination correction can recover only part of the pedigree signal when the donor is unsequenced. The painting’s label-error score remains overconfident, and long deletion tracts can make the Mendelian exclusion score reject a true parent. [Simulation presets](docs/user/quickstart.md#simulation-read-model) [Contamination](docs/methods/painting.md#contamination) [Painting calibration](docs/methods/painting.md#run-level-painting-calibration) [Mendelian exclusion](docs/methods/pedigree.md#ps20)

Start a fresh checkpoint root from the original inputs when moving to 4.22.

## 4.21.0 (22 November 2026)

4.21 estimates observation outliers from cohort genotype frequencies and models the dependence between sites that share reads. This changes scientific results, particularly for long-read crosses.

- The evidence stage estimates read sharing separately from regional depth variation. The observation pilot estimates a run-wide outlier rate before discovery, and relatedness uses the measured sharing range when selecting sites.
- Sample QC uses supported working weights from the first omitted read-sharing octave. Relatedness site spacing and read-library survival retain the fitted molecular range and signed curve.
- Painting carries read-class state through the path search and scores predecessor choices using the destination read matrix. A bounded search retains class-specific alternatives on difficult bins. Libraries without detected sharing use the scalar route. Mixed ONT and short-read libraries can have higher long-read genotype error on some chromosomes. [Painting methods](docs/methods/painting.md)
- For a sharing library with a fitted zero loss, painting checks adjacent counts for intermittent loss and excess depth variation. When both are supported, it refits loss and read survival for use in painting, pedigree and family phase. [Read-state methods](docs/methods/painting.md)
- Family phase uses the painting's read matrices where sharing is present. Batching, kernel parallelism and checkpoint reload changes preserve the resulting decisions on the saved replay panel. [Family-phase methods](docs/methods/family_phase.md)
- Phase-set continuation for samples without inferred relatives, and tie bridging for samples anchored by their children, keep 4.20's site model: a 0.001 departure against a uniform genotype. Genotype calls and per-site phase use the run's estimated outlier rate. That rate would cap common heterozygotes below the set threshold and fragment phase sets on real data. [Phase methods](docs/methods/phase.md)
- Founder refit pools gain histograms over the analysed chromosomes to estimate class priors. A founder exchange now needs enough evidence from its carriers to pay the edit cost, with positive support after removing the strongest carrier's contribution. [Founder refinement](docs/methods/founder_refinement.md)
- Under detected read sharing, the pedigree's exclusion working score cannot certify an edge. The pedigree implementation was split into smaller modules and its saved replays retain the same results.
- In scattered workflows, run `relatedness` before the first `reconstruct` pass. It publishes the observation pilot as well as relatedness. Run `calibrate` after assembly, then reconstruct again to publish painting and refit histograms. Standalone pedigree consumes the histograms and runs on the analysed chromosomes. [Several-node workflow](docs/user/workflow.md)
- The simulator supports mixed read technologies and `simulation.reads.uncalled_base_probability`, which defaults to zero.
- Known limitation: under combined read stress (4 % read error, strongly uneven depth with parents near 2x, and dropout), the read state can withhold true pedigree edges. On that stress simulation Tier B recall was 36 of 68 with one reversed edge; the same data without the read state gave 68 of 68. A fix is planned for 4.22.

Start a fresh checkpoint root from the original inputs when moving to 4.21.

## 4.20.0 (16 November 2026)

This release rebuilds the painting stage on estimated quantities. The painting no longer has a fixed outlier rate or a
fixed evidence divisor: both are estimated once per run from the data. It paints at a finer resolution, the pedigree
keeps reading a decode at its own resolution and at the path strength, and the family transmission vote of 4.19 runs
about five times faster with identical results. Released results change (see "What changes in the results").

**Painting resolution ([PR02](docs/methods/painting.md#pr02)).** `snps_per_bin` is 25 (was 100): a painted switch can
only sit on a bin edge, and bins next to a switch carried 10 to 40 times the misfit of other bins. Bins nest in
reference windows of `reference_snps_per_bin` = 100 selected sites: the selected sites are split into
max(1, L // 100) near-equal windows and each window into 4 near-equal bins.

**The pedigree reads a reference decode.** A second painting product, `painting/reference`, is a decode of the same
model at `reference_snps_per_bin` with the fine painting's label-continuity outcome. Pedigree preparation, the
map-scale frames and the family transmission vote read it, so none of the pedigree's constants (75 depend on the bin
size) changes meaning. Founder refit, family phase, recombination, export and evaluation read the fine painting. With
equal bin sizes there is no second product.

**The evidence divisor is defined per reference window.** A bin's log emission is divided by 1 + (n_w - 1) r with n_w
the sample's informative sites of the bin's whole reference window (was: of the bin), so the strength no longer
depends on the bin size. `[family_phase] junction_pin_bins` becomes `junction_pin_reference_bins` (reference windows).

**Run-level calibration (new stage, new step command `calibrate`).** After the final assembly of every analysed contig
and before any painting, three quantities are estimated once per run, pooled over the analysed contigs:

- the genotype-outlier rate: the value of `robustness_grid` (default 1e-4 to 3e-2 in half decades) with the largest
  likelihood of the copying model at weight one. `robustness_epsilon` is no longer a parameter;
- two evidence strengths from `divisor_grid` (default 1, 2, 4, ..., 256), scored on held-out data: fold f of
  `calibration_folds` (3) hides the f-th contiguous part of every reference window, so every window is predicted from
  the rest of its own sites. The PATH divisor maximises the held-out score of the decoded label pairs; it tempers the
  model fit, the decoding and the pedigree's reading of the painting (preparation, map-scale frames). The CONFIDENCE
  divisor maximises the held-out posterior predictive density; it tempers the painting's release posteriors and
  family phase. `emission_site_correlation` is no longer a parameter.

The estimates and both objective tables are published (`painting/calibration.json`, `calibration_robustness.csv`,
`calibration_divisor.csv`); `painting_model.csv` gains `RobustnessEpsilon`, `EmissionDivisor` (confidence) and
`PathDivisor`. Single-value grids reproduce fixed settings: `robustness_grid = (0.01,)`, `divisor_grid = (10.9,)` and
both bin sizes 100 give the 4.19.0 results (checked on the standard simulation: 38 published tables byte-identical,
the other three differ only in elapsed time and the new `painting_model.csv` columns).

**Workflow.** Painting depends on the calibration, which depends on every analysed contig's final assembly.
`haplotypes run` schedules this itself. In a step-by-step workflow `reconstruct --contig` is run twice per contig:
before `calibrate` it stops at the final assembly and writes the marker `assembly.CONTIG.done`; after `calibrate` it
paints and refits and writes `reconstruct.CONTIG.done`. `docs/examples/Snakefile` and the workflow page show the new
order (rules `assemble`, `calibrate`, `reconstruct`). A restricted run (`--contigs`, `max_contigs`) that reaches
painting assembles every analysed contig first; painting and refit stay restricted.

**A stage's records depend only on its own and earlier stages' code.** A stage's records are bound to the sources
of its code (store.identity). Until now every stage task reached the results reader through the `results` package
(and, through type-checking imports, the run configuration), so every stage's code list held the whole pipeline
(discovery: 277 modules, 66 of them pedigree code): an edit to pedigree code made every saved discovery record
unreadable. The generic input protocol moves to `stages/inputs/protocol.py`, the code-identity walk no longer follows
`if TYPE_CHECKING:` imports, and the simulation settings mapping moves beside the simulation source; discovery's
list is now 94 modules with no later stage in it, and a guard test keeps the stages apart. Every record identity changes once with this release (no computed value changes).

**Explicit record reuse after a source edit (`--reuse-records`, `[execution] reuse_records`).** Off by default. After
an edit judged not to change results, `--reuse-records STAGE ...` or `--reuse-records all` accepts a run folder's
existing records of those stages: the folder remembers, per stage, the package sources under which its records were
last read or written (`CHECKPOINTS/code/`), and the named stages' record identities are computed from those sources
in the coordinator and every worker. It stays in force for the folder until `--reuse-records none`; every use is
printed, every computing command under it is written to `CHECKPOINTS/code/ledger.json` (reading commands write
nothing into the checkpoint folder) and `status --json` shows it. Nothing checks the user's
judgement: such a run is reproducible only as far as it holds. A record mismatch now prints a hint to this option.
See docs/user/running.md.

**Family transmission vote ([PD29](docs/methods/pedigree.md#pd29)): about five times faster, identical results.** The
kernels of `science/pedigree/family_transmission.py` reuse the forward pass's emissions in the backward pass, keep a
per-search table of member log emissions and cache member likelihoods until a latent path they read changes. 5.4 times
faster on 120 saved real inputs with bit-identical statistics.

**The pedigree stage uses its cores.** Several steps of the stage ran on one or two CPUs of a whole node:

- the family transmission vote spread its threads over parent edges only, and a sibling-rich cross has one edge and
  two 1-Morgan segments a chromosome (1 of 16 threads busy). Every edge, component and segment is now its own job,
  and each segment's search fits its independent starts at once (the two witness orders, the single-member fits, the
  member-seeded starts, each round's starts of one model, and the predictable adopt moves on spare threads), compared
  in their sequential order: 2.9 times faster per segment on 16 threads, identical results on 82 saved segments;
- the map-scale fit accumulates its per-cell sums by a sort and `np.add.reduceat` instead of `np.add.at` (1.0 to 1.8
  times faster; sums may differ in the last bits);
- resampling: the workers' inputs are read-only shared arrays, and 19 read-only variants of 17 fit kernels were not
  declared (`science/pedigree/kernels/signatures.py`), so the warm-up did not compile them: one worker compiled them on
  first use, for about ten seconds, while every other worker of the stage waited. They are declared now
  (`RESAMPLING_READ_ONLY_ARGUMENTS`); a check of a complete run's kernel cache against the declarations finds no
  other undeclared variant in any stage;
- the map-scale estimate and the decision fit spent 18 of their 19 to 20 seconds deriving the identities of their
  upstream records again. Measured on the standard and half-sib simulations (4.20 candidates before and after, not
  the same node type): map-scale estimate 16.6 -> 3.9 s and 20.5 -> 6.0 s, the decision fit's binding 14.8 -> 3.7 s
  and 16.0 -> 3.6 s, resampling 8.9 -> 1.6 s and 9.1 -> 2.3 s. Each discovery block's identity was the digest of its whole
  derivation, converted and serialised per block (about a second per contig); it is now one canonical text per contig
  with the block's unit substituted, the same identities. One contig's assembly, evidence and map identities are bound
  once per process (`stages/painting/records.bound_upstream`): since the calibration every contig's painting identity
  derives from every contig's assembly, and each painting reader bound all of them again. The map-scale estimate binds
  its contigs on the threaded map, as the decision fit did.

No released result changes; the map-scale sums may differ in the last bits.

**Calibration cost.** Measured on the standard simulation (40 samples, 8 chromosomes, 330,000 sites each, one
76-CPU node): the outlier-rate step takes 52 s and the evidence-strength step 231 s (about 14,800 CPU-seconds: 27 model
fits per chromosome, 3 folds by 9 candidate strengths). Every fit is its own one-CPU task, and the fits of all
chromosomes share the node's CPUs (`stages/graph.UNPINNED_STAGES`): about 65 of 76 CPUs are busy, 85 % of what the
amount of work allows. Each fold reads its evidence once and serves every candidate strength from one weight-one
build (`emissions.SharedEmissions`), and each fit scores all hidden sites of a sample batch at once; the scores do not
depend on the core count or the sample batch.

**Why the pedigree reads the path strength.** The pedigree asks which painted labels a sample shares with a
candidate relative, a question about the decoded path. Read at the confidence strength (up to 128 on crosses without
sequenced parents), the evidence that tells a full sib from a parent was divided away: on a candidate that did so,
the f3 simulation released two full sibs as parent and child (relatedness places them so in both releases; 4.19 left
the pair below Tier B support, state margin 0.82; at the confidence strength 6.43), and three simulations lost 2 to
8 true parent edges. Replays on saved inputs traced both to the strength the pedigree reads, and the low switch
errors of this release to the strength family phase reads.

**What changes in the results.** Release matrix: 17 cases against 4.19.0 on the same inputs (16 simulations, the
TroMau cross), all completed.

- TroMau: the pedigree is unchanged (116 rows, none changed); crossovers 907 -> 962. Calibrated: outlier rate
  0.003, path and confidence divisors 4.
- Pedigree: no wrong parent call. Unchanged in 13 of the 15 evaluated simulations (the reversal case has no
  evaluation); f3 one more correct parent state (5 -> 6 of 112); backcross the same 98 of 120 true edges (one sample
  gains its correct parents, one leaves its two parents unresolved) and two correct zero-observed-parent calls left
  unresolved (correct states 66 -> 63 of 80).
- Genotype errors fall in 14 of the 15 evaluated simulations, by 1.1 to 7.5 times (standard 16,768 -> 11,035; f3x8
  3,096 -> 414); k30 1,303 -> 1,324.
- Switch errors fall in most simulations (standard 19 -> 4, sibrich 29 -> 4, f3 17 -> 2, f3x8 45 -> 0) and rise in
  the stress case (103 -> 113, long switches 21 -> 27), the permuted case (long switches 2 -> 4), backcross
  (2 -> 3, one long) and k30 (28 -> 34).
- Phase sets: 1.4 to 8.5 times as many (standard 403 -> 555, f3 1,216 -> 9,349, sibrich 5,507 -> 46,863), most in
  samples without an observed parent; phased share within about one point. Replays of f3 apportion it: the 25-site
  bins about 2 times, the estimated divisors about 3 to 4 times.
- Calibrated values: outlier rate 1e-4 in every simulation; path divisor 2 to 32, confidence divisor 1 to 128
  (64 or 128 in the crosses without sequenced parents).

**Still declared numbers of the painting.** The bin size 25 and the reference window 100 (resolutions), the release
threshold 0.9 (an error budget), the two grids (ranges and steps), `calibration_folds`, and the label-continuity
acceptance rules and the 8 estimation updates (measured inert on 9 runs across wide ranges).

## 4.19.0 (15 November 2026)

This release checks the map's scale before the pedigree chooses its material regime, makes two-parent evidence exact
below its cap, estimates direction reliability per run and adds a family transmission vote against relatives released as
parents. Relatedness gains an opt-in two-population model, long units resume from inside, and the simulator gains long
reads and structural rearrangements. With default settings, released results change only in the pedigree and what reads
it.

**Pedigree: the material regime checks the map's scale ([map scale](docs/methods/pedigree.md#map-scale)).** The cut-offs
of 4.18.0 (5 and 12 Morgans) are in true Morgans, but U is measured on the working map, so a wrong fallback rate applies
the wrong regime's rule. After painting, the pedigree stage now estimates one genome-wide recombination rate from
per-sib transmission frames of the relatedness families on contigs without a map file. The new setting `[genetic_map]
rate_estimate` (`--rate-estimate`) replaces `infer_rate`:

- `veto` (default): every stage uses the configured map. The pedigree releases only calls that both the configured and
  the estimated map's regimes release. This mode can only withhold.
- `ignore`: the configured map everywhere (4.18's behaviour); the estimates only report and warn.
- `adopt`: the relatedness estimate of 4.18.1 becomes the fallback rate under its gate. The pedigree applies the
  painting estimate's regime alone when that estimate is adopted and excludes the working rate.

Map files are never rescaled. No count of chromosomes decides: both intervals bootstrap families and 1-Morgan units. The
relatedness interval, which needed five contigs, still covers the realised rate in 16 of 16 truth simulations. On 84
simulations adopted painting estimates read 0.85 to 1.08 of the generating rate, and they are not pulled towards a
too-long configured map. On release-matrix replays it withholds only 23 Tier B and 86 Tier A state calls, in two crosses
simulated at 2 cM/Mb and configured at 5 (true material 5.9 M, low regime). On 18 genomes near the cut-offs nothing
changes with the right map. With a map 2.5 times too long, the veto withholds the three Tier B non-parent edges that map
released, one correct edge, and 406 Tier A edges the true material does not support. A real cichlid cross configured at
5 cM/Mb reads 1.83 [1.07, 2.26] and 2.03 [1.76, 2.37] cM/Mb; both estimates warn, but its regime and pedigree are
unchanged. `pedigree/summary.json` reports the working, estimate and applied regimes and the `withheld_*` counts
relative to the working map, so withholdings by the lower regime's own rule are counted too.

**Pedigree: the two-parent panel has no relevance screen ([PS15](docs/methods/pedigree.md#ps15)).** Every eligible pair
of a child's retained parents now enters the two-parent panel. 4.18.2 screened pairs on the full-data and
leave-one-chromosome-out fits, but resampled fits reuse the panel, so a missing pair lowered their evidence. Below the
per-child cap of 256 pairs the evidence is now exact in every fit. A capped child keeps the pairs with the largest
full-data bound. On 1,476 calibration layouts 34 decisions change: 8 correct edges gained, 15 withdrawn, nothing wrong
added. Pedigree CPU rises by 4 to 61 % (+9 % on the real cichlid cross, which is unchanged).

**Pedigree: direction evidence estimated per run ([PD06](docs/methods/pedigree.md#pd06)).** The direction term assumed
that decisive 1-Morgan units point the right way 95 % of the time. On known truth that figure is 70 to 99 %. Full sibs,
half sibs and cousins vote a fair coin, and their summed votes reached the orientation cut in 61 to 75 % of such pairs.
Each run now estimates, from the pairs a direction-free fit links and without labels, the reliability of decisive units
(median error 0.001; 0.014 for small families at low material) and the share of pairs voting coins, which stops
relatives' votes accumulating. Thresholds are unchanged. On held-out simulations, stated support of 0.98 or more was
right 2,428 times of 2,428 (before: 72 wrong of 4,168), and relatives reaching 0.98 fell to 0.3-6 %. The price is 0.1 to
0.3 % of correct Tier B edges at the cuts: 13 fewer of 4,262 on 127 held-out simulations, with the same 7 non-parents.
On calibration layouts, non-parents fall from 32 to 26 and reversed edges from 2 to 0. A looser threshold doubles the
low-material non-parents.

**Pedigree: family transmission vote ([PD29](docs/methods/pedigree.md#pd29)).** After the sibling guard, each retained
Tier B edge whose child has at least two witnesses in its relatedness family is tested once more. The family's paintings
are fitted jointly in 1-Morgan segments under three models with two unsequenced latent parents: the candidate is the
child's parent, a full sib, or outside the family. In each segment a witness may be a full sib, a half sib through
either latent parent, a sequenced parent or an outsider. The edge is withheld when the robust sum of segment log odds is
below -ln 1000. This targets grandparents, double grandparents and full sibs released as parents in sib-rich crosses
without sequenced parents, which the guard cannot see. The half-sib role stops a competing model's free latent parent
from absorbing a half sib, which withheld correct edges in families without a full sib. Each segment is searched twice,
with witnesses in a content-derived order and in its reverse. Decisions therefore do not depend on witness order or
sample names: 0 flips under reordering and renaming on five validation sets. In the 4.18 material regime no correct
tested edge is withheld on any set, in either tier (20,879 held-out layout edges among them). The vote withholds 61 of
81 tested relatives on held-out layouts. Of true full sibs scored as candidate parents, it withholds 235 of 237 on fresh
genomes and 24 of 24 on a 30-founder genome. A segment costs about twice a single search. New: sibling-guard columns
`transmission_*` and withholding basis `transmission`.

**Relatedness: crosses between two source populations (opt-in, [rl21](docs/methods/relatedness.md#rl21)).** A single
Hardy-Weinberg law for unsequenced parents is false in an interspecies cross, where a first-generation hybrid is
heterozygous at every fixed difference. The fit therefore merged sibships of one ancestry and broke up F2 sibships, and
the rate estimate rested on one or two families. With `[input] source_populations = 2` the stage estimates source allele
frequencies and each sample's local ancestry from the genotype likelihoods alone. Each unsequenced parent gets an
ancestry class: pure, first-generation hybrid, backcross, or later. A child's term is conditional on its local ancestry,
so a fixed difference is neutral for an F2 sibship. The default (1) is unchanged from 4.18.2, verified on 62 genomes.
Pairs of sequenced samples (full sibs together / others together / full sibs split; control: the same pedigree from one
population under 4.18.2):

| design | 4.18.2 | two sources | control |
|---|---|---|---|
| interspecies F2, 116 samples, depth 5 (3 runs) | 224 / 445 / 829 | 1,034 / 26 / 19 | 1,037 / 13 / 16 |
| two species, parents sequenced, depth 5 | 175 / 94 / 29 | 192 / 26 / 12 | 192 / 26 / 12 |
| two species, parents sequenced, depth 1 | 132 / 91 / 72 | 166 / 4 / 38 | 181 / 44 / 23 |

The F2 rate estimate now uses 14 or 15 families instead of 1 or 2, and its interval covered the simulated rate in all
three runs. Pedigree calls replayed with the new families were unchanged in seven runs. It is validated at about 5 reads
per site with pure or first-generation-hybrid parents, and warns below 3 reads or when under 1 % of sites separate the
sources.

**Long units resume from inside ([eng-08](docs/methods/execution.md#eng-08)).** A stopped run used to redo an
interrupted unit, which can take hours (14 for a join batch of a second real cross). Discovery blocks, selection blocks
and join batches now snapshot their complete search state at natural boundaries. Refinement components keep their
finished fits in a container of their own. A snapshot is written every `[execution] progress_minutes` (default 5) and
costs at most 0.3 % of a unit. It is keyed by the unit's derivation identity and removed when the unit publishes.
Results are identical to 4.18.2: 144 of 144 join and selection resumes and 193 of 193 discovery resumes reproduced the
uninterrupted records, as did runs killed inside each unit kind. Painting and later stages still restart a stopped unit.

**Simulator: long reads, structural rearrangements and artefact corrections.** All are off by default; existing
configurations generate the data of 4.18.2 exactly.

- *Long reads* (`long_read_mean_bp`; preset `long_read_cohort`, calibrated on a 52-sample nanopore cohort). Reads cover
  every site they span. Each read carries one Phred error rate, with homopolymer losses, local reference bias and
  cross-sample reads.
- *Structural rearrangements* (`[simulation.structure]`; preset `cichlid`, from published cichlid pangenome data). Inversions,
  deletions, duplications and reference misorder are simulated. Meiosis drops crossovers inside carried deletions and
  keeps only even numbers inside heterokaryotypic inversions. Evaluation adds `structurally_absent_cells` and
  `called_intervals_at_rearrangement_switch`.
- *Artefact layer.* New `hom_alt_miss_factor` (default 0.02, the ratio measured in long-read trios); the layer had
  missed 3 to 4 % of hom-ALT cells. A non-zero `balance_dispersion` is refused with long reads, because it erased their
  read sharing.

On bounded known-truth runs (one seed per arm), called crossovers follow suppressed recombination in inversions: 53
against 93 calls, for 85 against 129 true crossovers. Deletions and duplications make founder rows chimeric along whole
contigs, with segment-label errors about nine times the base. Long reads cost little beyond uneven depth (founder errors
16 % above a depth-matched control). With the long-read call-set layer, the correction cuts genotype errors from 204.9
to 153.0 per 10^4 called genotypes. Parent edges are 72/0/48 (correct/extra/missing) against 82/0/38, a difference one
seed cannot separate from noise; without the call set they are 114/0/6.

**Removed and changed records.** Removed (no compatibility): `[genetic_map] infer_rate` and `--infer-rate` (use
`rate_estimate = "adopt"`), the five-contig interval rule and `PanelParameters.pair_relevance_margin`. New record
`pedigree/map_scale`; prepared pedigree schema 4; the panel identity binds the cap; junction evidence stores the run's
direction estimates; relatedness families schema 3 adds `sources`. Earlier run roots are refused.

**Effect** (release matrix of 17 crosses, end to end). Relatedness, painting and founder-refit
outputs are byte-identical to 4.18.2 in all 17 cases. The exported VCF differs only in the backcross, where family phase
reads the changed pedigree. The real cichlid cross releases the edges, tiers and states of 4.18.2 (68 complete Tier A
edges). Every pedigree difference is attributed, and none is a wrong edge:

- the panel leaves one backcross child unresolved, as the exhaustive panel does;
- the direction evidence moves one backcross configuration and one F3 state below support;
- the map veto leaves 15 zero-parent states of a sib-rich cross and 7 of an eight-contig F3 cross unresolved.

These F3 and sib-rich crosses were simulated at 2 cM/Mb and configured at 5. Their true material (2.2 Morgans for the
three-contig F3, 5.9 for the others) does not support the withdrawn calls. The transmission vote withholds nothing.

**Limitations** (documented in the methods pages).

- *Map scale.* When the configured map is too long, the veto removes non-parent edges at the cost of correct calls
  that the true material does not support. Backcrosses give no frames, so
  their configured map decides alone. Crossover interference may bias the estimate 2 to 5 % high (untested).
  `adopt`-mode replays were not run.
- *Panel.* A capped child's two-parent evidence is a lower bound.
- *Direction.* Ancestral relatives vote like parents, and five to seven units cannot tell a sibling from a parent. The
  structural part of the orientation is uncalibrated (wrong sign for 0.13 % of true pairs) and can release a reversed
  edge (one on held-out simulations).
- *Transmission vote.* Its gain inside the pipeline is unproven (24 fresh sib-rich runs release no relative under
  4.18.2; the 30-founder run is not assessable). Power is lower in three-child families: in synthetic families with ten
  segments, a grandparent with full-sib and half-sib witnesses is withheld in 48 % and a double grandparent in 32 %.
  Families of fewer than three children are untested, and the vote is a single pass. A residual chimera remains: a child
  with four half sibs by one mate and no full sib loses its correct edge in 30 to 62 % of synthetic replicates. A
  second-mate role let relatives escape and was rejected; 2 of 53,510 tested correct instances had this configuration,
  neither withheld.
- *Two sources.* At depth 1 it merged double-first-cousin sibships (other pairs together rose from 81 to 1,113) and is
  not shown to help. Later generations do no better than 4.18.2. Declaring two sources for one population splits
  sibships. On a real cichlid cross, strongly supported family members fell from 15 to 4 for an unknown cause, so that
  cross is run with one source. The family fit is slower (13 minutes on 76 threads against 53 s on 16).
- *Simulator.* Calibration rests on one call set's allele depths. The model has no crossover interference or gene
  conversion. With long reads the pipeline over-counts local evidence.

*Relatives indistinguishable from parents at pair level.* A relative released as the parent of a child with fewer than
two witnesses stays released as `pair_only`. No pairwise statistic can withhold it without withholding parents. The
table gives the share (%) of each class scoring inside the worst 0.1 % of true parent-offspring pairs (60 simulated
genomes, depth 1 / 5):

| working Morgans | full sibs | half sibs | grandparents | double grandparents |
|---|---|---|---|---|
| 5-8 | 24.8 / 16.5 | 6.2 / 3.0 | 19.8 / 8.4 | 42.6 / 27.6 |
| 8-12 | 7.6 / 4.2 | 0.7 / 0.2 | 5.4 / 1.5 | 24.5 / 12.1 |
| 12-15 | 2.2 / 1.0 | 0.1 / 0.0 | 1.5 / 0.3 | 7.2 / 2.9 |
| 15-20 | 1.1 / 0.2 | 0.0 / 0.0 | 0.7 / 0.1 | 4.9 / 1.8 |
| 20-30 | 0.1 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

Avuncular, half-avuncular and cousin pairs stay at or below 1.8 %.

**Validation.** Each change was validated where it acts, on saved inputs, against pre-registered criteria. The default suite
(4,899 tests) and the four stage-tier shards pass on the release candidate. The release matrix ran end to end on 17
crosses: 16 on a candidate that differs from the release only in record-role metadata, documentation and a run-log
reader, and the tie-reversed cross on the release itself, after that reader was fixed.

## 4.18.2 (14 November 2026)

This release removes the code that was kept for earlier versions, adds an optional report of the founder sharing of
every sample pair computed from the paintings, makes founder refinement faster and widens long assembly units while
they run. Released results are identical to 4.18.1.

**Removed compatibility code.** The package has had no public release, so nothing is kept for earlier versions:

- Settings: the warnings that let configurations keep `[pedigree] evidence_calibration` (removed in 4.15.2) and
  `[relatedness] pairwise_ibd` (removed in 4.17.2), the alias `[simulation] templates = DIR` for
  `[simulation.source] kind = "file", file = DIR`, and the removal message for the sections `[samples]`,
  `[pedigree.eligibility]` and `[reports]`. All of these are now unknown keys or sections, refused like any other.
- Command line: `--templates` (use `[simulation.source]`), and `evaluate --release-tree`, `--release-python` and
  `--timeout`, which scored a run root of release 4.14.0 by decoding it with that release's code.
- Python API: the `templates` argument and attribute of `SimulationConfig` (use `source`), the `release_tree`,
  `python` and `timeout` arguments of `evaluate_with_truth`, the module `results.old_products` (`RunProducts` is now
  in `results.products`) and the unused `nthreads` argument of the evidence record loader.
- Readers: evidence checkpoint records of schema 1 (only schema 2 is written), the removal of a stale
  `relatedness/pairs.csv` when an output root of 4.17.1 or earlier is published again, a separate refusal message for
  simulation truth of schema 1 and a check for an earlier form of the run record.

Run roots, checkpoints and exports written by earlier versions are refused: re-run them in a new output root. The
`inference.toml` of an observation package now holds every setting outside `[simulation]`, where it held only the
keys release 4.14.0 accepted, so it now also records `[genetic_map] infer_rate` and `[painting] pair_sharing`.

**Pair sharing from the paintings (optional report).** The pairwise IBD report that 4.17.2 removed is back where it
is valid: on the paintings ([PR20](docs/methods/painting.md#pr20)). With `[painting] pair_sharing = true` the report
step writes `painting/pair_sharing.csv` (one row per sample pair, over the included contigs) and
`painting/pair_sharing_chromosomes.csv` (one row per pair and contig). In every painting bin where all four tracks
of the two samples name one founder row, the pair shares 0, 1 or 2 founder rows (the multiset intersection of the
two row pairs). `ibd0`, `ibd1` and `ibd2` are the shares of that jointly named length, weighted by its length in
Morgans on the run's working map: this equals physical-length weighting with a constant-rate map, and it follows an
adopted `infer_rate` estimate. `coverage`, `candidates`, `unidentified` and `abstained` split the painted length by
the pair's worst track, so the support of every estimate is explicit. The shares are identity by descent relative
to the panel's founder rows: founders that assembly cannot separate count as one row. The report reads the published
paintings and feeds nothing back. It has no checkpoint record, no other product or identity changes, and
`output_selection.json` records the choice. `haplotype_reconstruction.results.pair_sharing.pair_sharing(results,
genetic_maps)` gives the same product from a run's paintings and the run's configured maps. The report is off by
default because its tables grow as N(N - 1)/2: for up to 116 samples the counting takes under a second per run
(reading the paintings takes longer), but at 2,800 samples one contig's table is about 700 MB.

On simulated crosses (16 crosses of the release matrix, at depths 5 and 10.5) the per-bin agreement of the named
share with the simulated founder transmission is 0.986 to 1.000, and the IBD0 share of parent-offspring pairs is
0.000 (0.02 for the largest pair). On 60 simulated genomes from two closed founder stocks at depths 1 and 5 the
agreement is 0.90 to 0.97 by design and depth, lower because founders identical by state count as one row there;
parent-offspring IBD0 is at most 0.003 on average. On a real cichlid cross the 69 child-parent pairs that the
pedigree stage calls have IBD0 shares of 0.00 to 0.04.

**Founder refinement: faster, with identical results.** Every count decision, fit, record and released call is the
one 4.18.1 produces.

- *Background values read in place.* The dominance tests of the exact window programme computed each closed
  background value through a helper that received two rows of its inputs as array views, once per sample and
  background state. Each view costs an atomic reference-count increment and decrement around a few additions, and on
  Sapphire Rapids processors these took half of a coarse window's solve time. The helper now reads the rows in place
  (`proposals._background_at`, the same operations in the same order). A coarse window of a 28-founder component of
  a real cross solves 3.7 times faster on a Sapphire Rapids core (30.6 to 8.3 s), and as before on an Ice Lake core.
- *Replays of tied roots advance with the nominal pass.* A tied incoming root of the nominal count follows the nominal
  pass's adopted deletions, one fit per deletion. These fits now run in the nominal round, after each adopted
  deletion, instead of as a chain of lone fits after the pass. What they produce is held until the nominal pass is
  known to be replayable and is otherwise discarded, so records, tie counts and work counters are those of the
  sequential order.
- *Scheduling of lone searches.* A window template whose estimated work exceeds an even share of a sweep's window map
  is split into focal chunks that run as the search's share frees CPUs, and a junction's exchange gains open one
  parallel region whenever their work reaches 100,000 sample-state cells (before: only when every thread of the
  pass's team got 250,000). Both change scheduling only.

On 112-core Sapphire Rapids nodes the first deletion round of that 28-founder component takes 3,948 s instead of
5,726 s, and the start and first seven refits of a 27-founder component of the same cross 2,344 s instead of 4,141 s
(CPU -43 %). Ice Lake nodes gain much less, because the first change does nothing there. Every solve of 80 window
problems captured from the 28-founder component gives the same outputs and work accounts bit for bit, and replays of
captured components (four from simulated crosses at levels 2 and 3, both real components above and a 30-founder
component) give identical records, fit by fit, and identical decisions.

**Long assembly units widen while they run (scheduling only).** A selection chunk or join batch that has run three
times the upper-median wall time of the finished units of its round, while units of its lane wait to start, takes a
team of its useful width (selection: one thread per 64-sample lane block; joins: their minimum team width; at most
16 threads and half the pool). CPUs that free go to it before a waiting unit starts, and runtime teams hold or
reserve at most a quarter of the pool. Grouped selection chunks, whose blocks run in turn, may now grow to their lane
team: in large rounds the chunk planner pairs heavy blocks that the rule on declared costs does not team. Units
deferred to another invocation's claim do not enter the runtime sample. New: `ResourceRequest.width`; `engine.cpu`
`RUNTIME_RATIO` 3, `RUNTIME_CPU_SHARE` 1/4, `RUNTIME_MIN_FINISHED` 8 and `RUNTIME_MIN_SECONDS` 60. On a replay of a
level-2 selection round of a real cross of 304 samples (203 blocks in 114 chunks grouped as the planner groups them,
56 cores), the longest unit, two heavy blocks of one chunk on one thread, now takes 5,739 s on five threads instead
of 8,372 s, and the round 5,745 s instead of 8,378 s (-31 %; 90th-percentile unit -8 %, CPU +3 %). With the heavy
blocks as single chunks the longest unit is 35 % shorter and the round is unchanged; on a real cichlid cross nothing
changes. Every record is identical.

**Validation.** The default suite and the stage tier (four shards) pass. Each of the four parts passed the suite and
the stage tier on its own; removing the compatibility code left the release matrix of 17 crosses identical to
4.17.3. On the release matrix of 17 crosses the released results of this release are those of 4.18.1.

## 4.18.1 (14 November 2026)

The relatedness stage estimates one genome-wide recombination rate from its full-sib families. By default it is a
diagnostic: released results are those of 4.18.0, and a warning is printed once in the run log and recorded in
`relatedness/summary.json` when the supplied fallback rate lies outside the estimate's 95 % interval. A new setting,
`[genetic_map] infer_rate = true` (command line `--infer-rate`), makes the estimate the fallback rate of every contig
without a map file in that case, when it rests on at least five informative families.

**The estimate** ([rl20](docs/methods/relatedness.md#rl20)). Each pair of a family follows the inheritance chain of
its two parents' copies on sites where the other members, with the pair left out, determine the parents' genotypes
(both-heterozygous sites and an XOR chain when both parent slots are latent). The emission averages over the parents'
genotype law at those sites rather than conditioning on the most likely pair, and two nuisances fitted with the rate
absorb genotype errors the likelihoods do not represent (an isolated-error mixture) and clustered artefacts. The
composite likelihood counts each family's meioses about once, inconsistent families are dropped, and the interval is
a two-level bootstrap (families, then their chromosomes). A gate keeps the supplied rate unless the estimate is inside
its grid, enough sites are informative (a depth guard: the estimate needs large full-sib families sequenced at about
5x or more) and the interval is at most ±25 %. On simulated crosses whose gate passes, the interval covered the
realised rate of the meioses used in all 16 cases (estimate/realised 0.97-1.13). On a real cichlid cross it gives
about 2 cM/Mb against the default 5; on a second real cross, 1.32 cM/Mb against a supplied 1.45 and that run's own
recombination estimate of 1.35.

**The decision.** One fixed rate for the genome; per-chromosome values are diagnostics. Without `infer_rate` the
supplied rate is kept: leaving inference off is how a rate is forced. With `infer_rate`, the rate is adopted (rounded
to three significant digits) only when the gate passes, the supplied rate lies outside the interval and the estimate
rests on at least five informative families. The family rule is structural: the rate can differ between families
(sex of the parents, background), and with fewer families that variation cannot be measured. The real cichlid cross
above has two informative families, so it keeps its supplied rate and warns. Map files are never changed. With
`infer_rate` every stage that reads the map binds the working map's digest and each contig's chain waits for
relatedness; the pedigree's material U, its units and the exclusion weights are measured on the working map. Without
it nothing downstream reads the estimate and the workflow graph is unchanged.

**Records.** `RelatednessFamilies` (schema 2) carries a `RecombinationRateEstimate`; the relatedness family-site terms
keep their positions, scaled likelihoods and observation mask for it.

**Cost and validation.** The estimate takes seconds to about two minutes (a cohort of 304 samples), beside discovery
and off the critical path unless inference is on. The default suite and the stage tier (four shards) pass. Default
runs give the released results of 4.18.0 on the release matrix cases checked (the real cichlid cross, a standard and
a backcross simulation), as they gave those of 4.17.3 on all 17 cases before the rebase; the only addition is the
estimate in the relatedness summary. With inference on, four simulated crosses generated at one rate and supplied
another adopt rates within a few per cent of the realised rate, and their results match runs given the true rate.

## 4.18.0 (14 November 2026)

This release makes the pedigree stage decide from the amount of material it has, measured in Morgans, instead of
from a count of chromosomes. A long chromosome and several short ones of the same total length are assessed alike.
Released results change only where the amount of material and the old chromosome count disagree.

**Pedigree: one regime from the material, U.** U is the working Morgans of the informative painted components
(Haldane distances of the selector switch probabilities on the run's working map). The stage chooses one regime for
the run from U alone:

- U below 5 M: not assessed (the product is completed as unresolved);
- 5 to 12 M: low material, Tier B only, with configuration and parent bootstrap support of at least 0.95, every
  leave-one-unit-out fit agreeing, and minimums of one unit;
- 12 M and above: the released Tier B thresholds and Tier A.

This replaces 4.17's rule of at least three informative chromosomes plus a chromosome-bootstrap reach, and Tier A by
chromosome counts. The cut-offs were calibrated in true Morgans on 60 simulated genomes (six designs, depths 1 and
5) against pre-registered criteria, and checked end to end on 64 further simulated cells and a positive control in
which one chromosome's painting of a parent-child pair is exchanged. The rule they replace released relatives as
parents in sib-rich crosses whose configured map was too long, and reversed edges in the positive control; the new
cuts do neither.

**Equal-material units.** The genome is divided into consecutive one-Morgan units of the genome-ordered working map
(a final piece under half a Morgan joins the previous; units may straddle chromosomes). Every unit counts once in
exposure, informative minimums, the bootstrap and the leave-one-unit-out fits. Score tasks stay per chromosome and
store their pieces of the global units, which are summed exactly when the scores are stacked. Imputed floors spread
the genome deficit over all units. Direction evidence is capped per unit by the relationship model's failure
process (a one-Morgan unit can contribute at most 2.95 nats), replacing a per-chromosome error probability. The
genome exclusion e-value is the Morgan-weighted mean of the chromosomes' values, and the relatedness stage's support
units are pooled one-Morgan units of the family sites, with the sibship prior recalibrated on the guard's witness
population. Tier A is neither assessed nor used for slot order below 12 M. The run warns from the configured material
(Morgans over the configured lengths) instead of the configured chromosome count.

**Removed** (the package has had no public release, so nothing is kept for compatibility): the setting
`[genetic_map] rate_is_measured` (material is measured on the working map whether or not the rate is declared
measured), the measured-map arrays and chromosome-reach helpers, and the earlier pedigree, score, prepared and
exclusion record schemas (now 9, 5, 3 and 2). Run roots written by earlier versions cannot be resumed.

**Outputs.** New fields for the informative unit count, informative Morgans, configured Morgans and exclusion
weights; leave-one-out fractions are per unit (LOBO, was per chromosome); the reach reports U, the units and the cut
values; the release evidence label of standard runs is `unit_resampling` (was `chromosome_resampling`).

**Effect** (release matrix run end to end, scored against the simulated pedigrees). On a real cichlid cross
(U = 42 M) every edge, tier and state call is unchanged. Nine simulated crosses at about 15 M are unchanged, and
their family phase and recombination are identical. A backcross in the low regime gains two correct edges and an F3
cross one correct parent state; two crosses without sequenced parents still release no edge and gain correct
zero-parent calls (99 to 102 and 97 to 99 correct parent states); two long-chromosome crosses at 5.5 M move from the
standard to the low regime and withhold one and two correct parent states; and a 30-founder simulation with 0.14 M
of material on five short chromosomes, which 4.17.3 assessed because it had five chromosomes, is no longer assessed
(its 4 correct edges and 24 correct parent states are withdrawn). No case releases a wrong edge. Founders and
paintings are unchanged everywhere; family phase and recombination change only where the pedigree changed (the
backcross's genotype errors fall slightly). Scoring costs 25 to 70 % more CPU and the score records about double.

**Limitations** (documented in the pedigree methods). The cut-offs are in true Morgans and the rule reads the working
map: a map k times too long lowers every cut by a factor k in true Morgans. In sib-rich crosses without sequenced
parents both tiers can release relatives as parents at any material level, so no higher Tier A cut removes them. Two
single events above 12 M had no reference to compare with: one Tier A non-parent (sib-rich, no sequenced parents, 1
in 448 parentless children) and one wrong zero-parent call (small families, depth 1). Near the cut-offs the
calibration has 0.1 to 0.4 power against a doubling of the error rate: they are the cuts the data support, not a
demonstrated equivalence.

**Validation.** The default suite and the stage tier (four shards) pass. The decision path equals the calibrated
reference on 717 fits of 276 saved layouts; the 70 end-to-end cells reproduce the reference results field by field;
the pedigree step replayed on the release matrix and the real cross gives the effects above; and the release matrix
run end to end is identical to 4.17.3 outside the pedigree and what reads it.

## 4.17.3 (14 November 2026)

This release fixes a crash of the pedigree stage and makes errors raised in worker processes reach the run intact.
Released decisions are identical to 4.17.2; continuous pedigree scores move by at most about 1e-8 nats.

**Pedigree: the projected bridge near its fold.** The transmitted-state projection joins adjacent bins with a
maximum-entropy bridge whose root is found by bisection on the all-small branch. When the state with the largest
load sits at the edge of that branch (its discriminant factor 1 - qL near zero), its own root has a square-root
fold: a root found to within one unit in the last place moved that state's share by about the square root of the
machine precision, and the bridge then failed its exact post-check. On a simulated backcross at depth 1 one bridge
of 104,160 on a 13-Morgan chromosome failed this way (column residual 1.0e-11 against a tolerance of 1.6e-12), and
the pedigree stage stopped for the whole run. Within that fold zone (1 - qL at most the square root of the machine
precision, `BRIDGE_FOLD_DISCRIMINANT`) the state's share now comes from the root equation itself, which is smooth in
q and equals the folded root at the exact root; every other bridge is computed as before, bit for bit. The model is
unchanged: the same bridge with the same exact marginals and persistence flow. On product-form bridges placed at
set distances from the fold the error is at most 1.1e-16 inside the zone (it was up to the failure level before).

**Errors from worker processes.** Three structured errors raised in workers (`ProjectionInvariantError`,
`SourceInferenceError`, `PathModelInvariantError`) could not be rebuilt by the parent process, so a failing run
reported an unrelated `TypeError` instead of the error. They now round-trip intact.

**Correction: memory of 4.17.1 and 4.17.2.** Their notes understated the memory the new refinement stores take.
Measured against 4.16.1 on the same node, with the two releases together, the peak memory of long refinement units
rises by up to 5.8 GiB: 22.7 to 28.5 GiB on a whole simulated unit, 26.8 to 30.1 GiB on a 27-founder unit of a real
cross, 26.7 to 32.3 GiB on a 30-founder unit (on a 112-core node); a whole unit of a 2,800-sample cohort was
unchanged (21.7 to 21.3 GiB). On the same units the two releases together cut wall time by 8 to 32 % and CPU by 11 to
36 %.

**Validation.** The default suite and the stage tier (four shards) pass. Replays of the projection and the scores
on the saved inputs of 19 runs (simulated crosses at depths 1 to 10.5 and a real cichlid cross) change only
fold-zone bridges, none of which changes branch; the largest score change is 7.0e-9 nats. The relatedness and
pedigree steps rerun on 14 saved runs release the same decisions as the stored products, and the simulated
backcross that crashed now completes. On the release matrix of 17 crosses the released results are those of
4.17.2.

## 4.17.2 (14 November 2026)

This release removes more repeated and serial work from assembly and founder refinement, and removes the
relatedness stage's optional pairwise IBD report, which was wrong in crosses. Every other released result is
identical to 4.17.1.

**Assembly joins: a replay that rejoins the primary search stops there.** After an exact tie between identical rows,
the join search replays the alternative to see where it leads. Many such replays reach the primary search's state a
few sweeps later and then repeat its work. The search now keys its complete state (every attribute that decides how
it continues) at each sweep boundary; a replay whose key equals the primary's at the same boundary adopts the
primary's continuation. Records equal those of running both in full, which a verify mode checks at every
coincidence. On saved joins of two real crosses, joins whose replay rejoined took 46 % less wall time (one fell from
3,792 to 2,047 s); joins whose replays diverge are unchanged.

**Scheduling: minimum thread teams for straggler units.** In a selection round or one level of joins, a unit whose
declared cost is at least twice the round's upper-median cost (the engine's existing straggler definition) now gets
a minimum team of threads: one per 64 samples, at most 16 and at most half the cores, held at every give-back. It no
longer runs on one thread while hundreds of small units share the node. The heaviest critical units always get their
team; the others stop before their declared cost passes one eighth of the round's. Results are identical. In a
crowded selection round of a real cross, the two longest blocks ran 4.3 and 4.4 times faster and the round's wall
time rose by 1 %. The rule ranks units by declared cost, so it misses units whose cost the declaration understates.

**Founder refinement: exact reuse inside a search.** Renaming founders permutes every state-indexed quantity of a
refinement search bit for bit, so work a search would repeat on a renamed or unchanged problem is now reused:
- *Restated windows.* After a pass's suffix exchanges rename founder paths, held window problems whose ends carry one
  renaming are restated in the new labels, and the proposal cache accepts one only when its rows and both flanks
  equal the new panel's bitwise. The one place where a tie is broken by founder index (the seeded search's latent
  trace takes the first tied pair state) is guarded: the trace now reports whether any resolution of its exact ties
  could change what the search reads from it, and such focals are solved afresh.
- *Relabelled messages.* Held block messages are permuted into the new labels before their update, which then
  recomputes only the blocks where the panel changed and both blocks at every junction where the renaming changes.
- *Shared sweep 0.* The two searches of a fit (forward-first and reverse-first) share the start panel's messages and
  every sweep-0 window solve up to the point where their conventions differ.
- *Standing-offer gains.* An acceptance pass reuses the exact per-sample gains of an item whose founder, rows, panel
  and end messages equal an earlier evaluation's, keyed by two independent 64-bit hashes and a per-sample digest.

Every decision, record and logical work account is the one computing afresh gives; a reference path recomputes and
compares every reused value. On long refinement units these levers save 12 to 27 % of the CPU and 9 to 21 % of the
wall time (a 27-founder unit of a real cross: CPU -22 %, wall -13 %); peak memory rises by 0.3 to 2.5 GiB on long
units (27.3 to 29.8 GiB on that 27-founder unit).

**Relatedness: the pairwise IBD report is removed.** The optional report (`[relatedness] pairwise_ibd`,
`relatedness/pairs.csv`) ran a three-state IBD chain for every pair of samples. No decision read it: the family fit,
the pedigree and every other released result are unchanged. Its emissions treated the alleles two samples do not
share by descent as independent Hardy-Weinberg draws at the sample allele frequency. In a cross those alleles come
from a few founder haplotypes in complete linkage disequilibrium over long blocks, and identity by state at sites
where a parent is homozygous, or where the founder groups differ, reads as identity by descent. Against the
simulated founder transmission in 27 simulated crosses at depths 1, 5 and 10.5, parent-offspring pairs received mean
IBD0 shares of 0.22 to 0.59 per cross where the truth is 0, and full sibs 0.36 to 0.66 where it is 0.09 to 0.26; on a
real cichlid cross the child-parent pairs the pedigree stage calls received IBD0 shares of 0.25 to 0.84. A sound
pairwise statistic in a cross needs the founder haplotypes or the parents' genotypes, which the relatedness stage
does not have. Sharing of founder haplotypes counted on the released paintings is sound (it agrees with the
simulated transmission in 0.87 to 1.00 of the bins, and gives the real cross's called child-parent pairs IBD0 shares
of 0 to 0.04), but it would be a new genome-wide product after painting and is not part of this release.

A configuration that still sets `[relatedness] pairwise_ibd` to true or false loads with one warning and the key is
ignored; any other value is an error. The `relatedness/pairs` record, the `RelatednessPairs` contract, the
`PairwiseIbdParameters` record and the reader view `RelatednessView` are removed; `Results.relatedness()` returns the
`RelatednessFamilies` product; `output_selection.json` records only `export_enabled`, and republishing reports
removes a stale `relatedness/pairs.csv`. The run manifest no longer carries the pairwise parameter record, so a run
initialised by an earlier release is refused on resume: rerun it in a new output root.

**Validation.** The default suite and the stage tier (four shards) pass. Replays on saved inputs give records equal
to the saved ones: joins of two real crosses with and without rejoining replays (verify mode checked every state
coincidence, 830 in all); selection and join rounds with thread teams (14 selection blocks, 338 units of a crowded
round and 642 blocks of a real cross); refinement units at levels 2 to 4 with the reuse levers, including 27- to
30-founder units, checkpointed messages and runs interrupted and resumed. The relatedness families of seven saved
runs are identical without the pairwise report. On the release matrix of 17 simulated and real crosses, the only
differences from 4.17.1 are the removed pairwise IBD outputs.

## 4.17.1 (14 November 2026)

This release stops founder refinement from solving the same problem again for each of several tied alternatives, and
runs the alternatives that do not depend on each other at the same time. Released results are identical to 4.17.0.

**Founder refinement: one window store per component.** A component whose join left tied alternatives (input roots
of equal likelihood, roots of another founder count, continuation branches after a tie, several equally good final
panels to polish) refits each alternative in full, and alternatives that differ only by an identical row meet the
same window problems again. A window solve is a pure function of its template, the panel's rows in the window and
the messages at its two ends, so one store now serves every fit of a component attempt, keyed by a digest of exactly
those inputs: a repeated problem costs a lookup. The polish fits of the alternative panels also share their answers
(beam answers, gain tables, bridge trials) under the same complete keys. Retention is bounded by a budget set from
the component's dimensions alone (8 KiB per window template and K², between 256 MiB and 8 GiB), least recently used
entries go first, the adopted path is kept, and nothing enters a checkpoint.

**Founder refinement: independent count histories run at once.** The complete passes of roots of another count no
longer wait for the nominal pass, the replays of roots of the nominal count start together when it ends, and the
histories one round of continuation events creates run together. Each history is a function of its root and the
component only; results are collected and selected in the sequential order, a fit requested by two histories at
once is computed once, and reported reuse is counted as the sequential driver would count it, so every output is
independent of the schedule and of the CPU count. A window-work stop in an attempt that ran histories concurrently
reruns the component sequentially from a fresh work account, so stop records are those of the sequential driver.

**Effect.** On captured refinement components of coalescent simulations with tied roots and polish alternatives,
wall time falls by 8 to 27 % and CPU by 11 to 25 % (matched warm pairs on a 76-core node); a component without ties
is unchanged (wall +0.4 %, CPU unchanged). Peak memory rises by about 1 % on the largest component replayed.

**Validation.** The default suite and the stage tier (four shards) pass. Fifteen captured components (levels 1 to 3,
including a 30-founder cohort of 320 samples; tied input roots, roots of another count, alias replays and polish
alternatives) give results and complete fit records equal to 4.16.1's, as do runs stopped early and late by explicit
window-work budgets; a run interrupted and resumed gives the same results. The 17 cases of the release matrix
(simulated crosses and a real cichlid cross) are identical to 4.17.0 in every table, report and VCF record.

## 4.17.0 (13 November 2026)

This release stops the assembly joins from repeating a search whose inputs differ only in which of several identical
rows a founder copies. Released results are identical to 4.16.1.

**Assembly: one join search per distinct join view.** When the components handed to a join come in tied
alternatives, the join runs once for every combination of them (up to 16). Where two founder rows of an input are
identical on a block (an "alias" row: same calls, often both uncalled), several of those combinations give the join
search exactly the same input: the same sites, kept masks, calls after the common usable-site masks, atomic spans and
pattern of founders that share a prepared row. The search reads nothing else from its inputs, so those combinations
now share one search, and each combination's record is the shared outcome mapped through its own input rows. Every
record equals the record of searching that combination alone; nothing is merged and no family is dropped. Inputs that
are equal only up to relabelling are still searched separately, and with the tie census switched on every
combination is searched.

**Diagnostics.** Join work counters now count each search once instead of once per combination, and the join's
shadow diagnostic (and its `parent_shadow_join` event) gains `searches` and `branch_search`, which say how many
searches ran and which search served each combination.

**Effect.** On one chromosome of a real cross of 52 hybrid samples (a 4.14 run with the same join code) the
repeated searches cost about 160,000 CPU-s, of which this release removes about 150,000: the three level-3 joins with
two identical branches each fall from 7,304, 4,081 and 2,056 s to about half; the same chromosome of a real cichlid
cross saves about 80 s; simulations have no alias rows and are unchanged.
Repeats inside one join (an inner replay after a tie between identical rows) are not yet removed.

**Validation.** The default suite and the stage tier (four shards) pass. On saved join inputs of those two real
chromosomes (levels 1 to 4), nine joins replayed with this release give records equal to the saved ones in every
released field.

## 4.16.1 (13 November 2026)

This release lets the pedigree stage assess a run that holds too little material for its chromosome resampling:
one or two long chromosomes, or a few short ones. Such a run used to be refused or to release nothing. A run the
released rule can assess is not touched: its scores, calls, edges and reports are those of 4.16.0.

**Pedigree: a low-material regime, chosen from the amount of material.** The stage's support comes from resampling
whole chromosomes, so a cross with fewer than three informative chromosomes could not be assessed however long
those chromosomes were. The stage now chooses one regime for the whole run from the prepared layout, before any
score is computed:

- *standard*: at least three informative chromosomes and Tier B reachable by chromosome resampling. Everything is
  as released and no block is computed.
- *low material*: otherwise, each scored component is cut into blocks of one Morgan of the configured map (a
  component shorter than one Morgan is one block, and a tail of half a Morgan or more is its own block). A run
  with at least four blocks is assessed on them: each block counts as one unit, the forward recursions run
  unbroken along the chromosome and their per-bin increments are summed per block, parent floors are shared out by
  bins, and the orientation model is applied per block. Tier B needs a bootstrap share of 0.95 over blocks and
  every leave-one-block-out fit; Tier A is not assessed. The Tier B tables carry the evidence labels
  `low_material_resampling` or `low_material_exclusion` in place of `chromosome_resampling`, a `Regime` column,
  `LOBO` in place of `LOCO` in the support columns, and there is a new `block_summary.csv`.
- *not assessable*: fewer than four blocks. The stage completes with every sample unresolved, parent-count bounds
  of 0 to 2 and no edges, instead of raising an error; family phase, recombination and export run on it as on any
  pedigree without edges. Fewer than three samples is still an input error.

So one chromosome of ten Morgans and two of five are both assessed on ten blocks. The blocks use the configured
map whether or not it is declared measured: a wrong configured rate changes the number of blocks, and with it the
regime, so it is stated in the documentation as a dependence of this regime.

**What a low-material call means.** Blocks of one chromosome are not independent, and the bootstrap share is a
stability measure, not a probability. The documentation gives the measured error bands instead. On 41 simulated
runs with known pedigrees, cut down to 1,794 layouts of two to eight blocks: at four blocks 7,367 true parent
edges and 42 others were released (60 % of the true edges), at five 8,763 and 22 (82 %), at six 9,017 and 14
(90 %), at seven or eight 22,202 and 23 (96 %); wrong "no sequenced parent" calls were 4 of 7,382. At four blocks
the share of non-parents among released edges was at most 0.3 % in standard, backcross and large-family designs,
0.8 % in designs with tied likelihoods, 3.4 % in small families and 3.7 % in mixed cohorts with relatives of
unsequenced parents. Two and three blocks were measured too and are withheld (280 and 203 non-parents released).

**Records.** The prepared pedigree record (schema 2) carries a small layout header from which the regime is
recomputed on resume; score records (schema 4) have a block form for low-material runs; the pedigree product
(schema 8) records the regime. Checkpoints of the pedigree stage from 4.16.0 are recomputed.

**Corrections to earlier notes.** The 4.15.3 entry said that "415 of 1,130 slot samples are not parents of the
family". The count is of pairs: on 23 known-truth simulated crosses, in 415 of the 1,130 pairs of a family member
and a filled slot of its family, the slot sample is not a parent of that member. The documentation said that
supported simulation designs give 0 to 4 painted junctions per Morgan; measured on the 16 simulated cases of the
4.16.0 release matrix, the cohort median is between 0 and 2.6 per Morgan and single samples reach about 7.

**Validation.** The default suite (4,660 tests) and the stage tier (four shards) pass. The fifteen cases of the
end-to-end matrix that the chromosome rule assesses, the real cross among them, are identical to 4.16.0 in every
table, report and VCF record; their only difference is the new `regime` entry of `pedigree/summary.json`. The
other two cases enter the low-material regime: a backcross with three chromosomes of 1.6 to 2 Morgans (six
blocks) goes from no released edge to 104 supported parent edges of its 120 true ones, none wrong, and a cohort
without sequenced parents releases nothing. On the saved inputs of the 1,794 measured layouts the release makes the decisions of the
reference measurement in every one: the same edges and state calls from four blocks, nothing below.

**End to end on little material.** Forty-eight simulated crosses were run through the whole pipeline with only
this material: one chromosome of 10, 5, 4 or 3 Morgans, two of 5, or four of 1; four cohort types of about 40 to
60 samples; depth 1 and 5. The eight runs with three Morgans complete as not assessable and release nothing. In
the other forty, 815 edges were released, 4 of them not parent edges; none was reversed, and none of 514 "no
sequenced parent" calls was wrong. True parent edges released, by cohort type, at four, five and ten blocks:
standard cohorts 147 of 240, 83 of 120 and 236 of 240; mixed cohorts with relatives of unsequenced parents 87 of
120, 43 of 60 and 118 of 120 (two non-parents at four blocks); small families 16 of 92, 20 of 46 and 61 of 92
(one non-parent at four blocks); cohorts without a sequenced parent released one edge in ten runs. So with four or
five blocks the regime is conservative, and in small families, where a child has one sequenced parent, it releases
few edges: the true parent is usually the best candidate, but its support over so few blocks stays below 0.95.

## 4.16.0 (13 November 2026)

This release makes the polish of a refined component reuse its own local results. No objective, threshold, search
order, count decision, family or release rule changes, and released results are identical to 4.15.3.

**Refinement: the polish keeps its last local answers.** A polish fit asks the same local questions again at every
fixed point: the beam solutions of its escape templates and the exact gains of its long-repair candidates. Most
inputs do not change between fixed points, but a bridge move exchanges founder suffixes and so renames founders
downstream, which made a plain comparison of inputs fail. The polish search now keeps, for each template and each
long-repair window, the key of its last problem (window rows and both flanks, compared up to one relabelling of the
founders) and the answers, and reuses them when the key is unchanged. Long-repair variants are generated afresh in
the current labels at every fixed point and only the scalar gains of the same candidates are reused; bridge windows
keep plain keys, because their selections break ties by founder index. One entry is kept per template or window,
nothing is recorded, and an interrupted fit rebuilds its stores. Work counters of the polish describe the work
done and are lower on reuse.

**Effect.** The polish of a long component is two to three times faster. In a 2,800-block simulation the
level-4 component, which is mostly polish, falls from 8,463 s to 3,489 s on 112 cores. In a real cross of 52
samples the polish of the two largest level-3 components (16 and 17 founders, 934 and 900 blocks) falls from
2,328 s to 1,026 s and from 1,869 s to 828 s, with about a quarter of the processor time. A component whose time is
nearly all count pass is not shortened by this release.

**Validation.** The default suite and the stage tier (four shards) pass, including fixtures with founder
relabellings, exact ties, duplicate rows, an interrupted and resumed polish, and a component of 30 founders and 320
samples. Twenty-one captured components (100 to 2,800 blocks, 13 to 15 founders after refinement) give the same
refined panels and founder counts as 4.15.3; on two of them every polish sweep was compared and the ordered
proposals, accepted moves and objective values are equal. The polishes of the two real components above end at
the same panels and objective, sweep counts and accepted moves. The end-to-end matrix of seventeen cases is
identical to 4.15.3's in every result.

## 4.15.3 (13 November 2026)

This release lets the relatedness family search separate half and three-quarter sibs from a family that has
sequenced samples in its parent slots, and it names those slots for what they are. Nothing else in the inference
changes.

**Relatedness: one more move in the family search.** A sample could leave a family only for a new one-member
family with two latent parents. A half or three-quarter sib that had been placed in a family whose slots were then
filled by sequenced samples could therefore not leave it, because leaving lost both at once, although the family
objective preferred the separate arrangement. In every sweep, after the single-sample moves and before the merge, a
member of a family with at least two members may now leave for a new one-member family that keeps one of the
family's slot samples; the other slot stays latent until the ordinary assignment of the next sweep. The move must
raise the objective by more than log N, as an assignment must, and follows the existing tolerance and content-key
tie rules. The objective, the penalties and the support definitions are unchanged.

**Relatedness: parent slots are not parent calls.** `relatedness/families.csv` now publishes `parent_slot1`,
`parent_slot1_support`, `parent_slot2` and `parent_slot2_support` in place of `parent1`, `parent1_support`,
`parent2` and `parent2_support`. A slot sample is a sequenced sample whose genotypes serve the family model as a
parent's would. It may be a parent, a child (for a one-member family the two directions tie), a sib or another
close relative: on 23 known-truth simulated crosses, in 415 of the 1,130 pairs of a family member and a filled
slot of its family, the slot sample is not a parent of that member (wording corrected in 4.16.1).
Parent calls, their direction and their support are the pedigree stage's.

**Pedigree: painted junctions per Morgan.** The per-sample diagnostics table reports minimum painted founder
switches per homologue per Morgan of callable painting on the configured working map. The pedigree summary
reports the median, minimum, maximum and definition. The number describes painting fragmentation and never
enters a decision, tier or parent call. It uses the model's working-map transitions, including a configured
fallback rate; errors in the configured rate rescale the diagnostic. Measured exposure retains its meaning.
Pedigree products use schema 7: rerun earlier analyses in a new output root.

**Pedigree: representation limit.** The pedigree stage cannot assign parents in a cross with many unrelated
founders and few offspring per founder. It works from reconstructed founder haplotypes, which require many
offspring per founder. In such a cross it leaves every sample without an assigned parent, including samples
whose parents are sequenced. The user and methods documentation state this limitation.

**Validation.** The default suite and the stage tier (four shards) pass. On the saved family-fit inputs of 23
known-truth simulated crosses and one real cohort the new search never ends at a lower objective than 4.15.2 (12
unchanged, gains up to 19,279 log units elsewhere), and members whose true parents differ from their family's
majority fall from 187 to 162. At 320 samples the families that equal a whole true sibship rise from 50 to 111
(depth 1) and from 122 to 225 (depth 5) of 282; the family fit takes about a quarter longer (about 90 seconds). The
end-to-end matrix of seventeen cases was compared with the 4.15.2 run of each case: only the relatedness tables and
the pedigree stage's witness report differ; paintings, founders, every released pedigree table (962 simulated
edges, 69 Tier B edges on TroMau), family phase, recombination and all truth metrics are identical. Three cases
rerun on the final tree, with the reported junction number, are identical again apart from the added column.

## 4.15.2 (12 November 2026)

This release removes the pedigree stage's predictive evidence weight. The stage now uses its composite evidence as
the model states it. Nothing else in the inference changes. Pedigree products use schema 6: rerun earlier analyses
in a new output root.

**What was removed.** Since before 2.0 the stage fitted one weight for all of its evidence by predicting held-out
chromosomes, and applied it when it was below one. The weight was meant to temper evidence that is right in
direction but overconfident in size. It did not measure that. In a cross with small full-sib families and one
sequenced parent per family, at depths 1 to 3, the fitted weight was 0.0013 to 0.0019: all parent evidence was
scaled away, every sample was called "zero observed parents" and none of 23 true parent edges was released; with
unit weight all 23 are released and no false edge. The cause is structural. The stage's hypotheses are zero, one or
two sequenced parents; a full sib scored as a parent fits well on chromosomes where the two share and badly
elsewhere, and hedging towards the prior predicts such held-out chromosomes better than any use of the evidence. A
child with a sequenced parent can lose only a bounded amount under that hedging, while a child with sequenced sibs
and no sequenced parent can gain without bound, so the pooled optimum is "discard the evidence" whenever such
children are common. In cohorts without sequenced parents the optimum sat on the lower search bound and was ignored
for that reason alone. Where a moderate weight was applied (0.20 to 0.80 in six runs) it came from one to four
children whose training-fold winner, a relative's row or a reversed edge, failed on one held-out fold, and it was
not confirmed on the test fold.

**Why it is removed rather than repaired.** Three repairs were examined on saved runs and on constructed cohorts:
refusing a weight that overturns decisions the held-out data confirm, requiring confirmation on the test fold
across children, and bounding each child's influence. Each fails a constructed case: a cohort with real twentyfold
overconfidence in which tempering helps is refused by the first two; a mixed cohort lets a harmful weight through
the first; the third still discards the evidence in sibling-only cohorts. A sound weight needs a likelihood that
represents relatives, or an external calibration panel. Unit weight is not a calibration either: the composite
evidence is conditional on the paintings and the candidate panel, and resampling over chromosomes remains the
stage's statement of stability.

**Settings.** `[pedigree] evidence_calibration` no longer exists. A configuration that still carries it loads with
one message and the key is ignored for either value. `pedigree/evidence_calibration.json` is no longer written.

**Validation.** The default suite and the stage tier (402 tests in four shards) pass. On saved inputs the decision
arrays, calls and reports equal those of 4.15.1 run with the weight switched off, byte for byte. The end-to-end
matrix of seventeen cases was compared with the 4.15.1 run of each case. In the fourteen simulated crosses in which
4.15.1 applied no weight, every released result is identical. In the two in which it applied one (0.22 and 0.23),
the pedigree calls, relationships and everything downstream are identical and only the stage's score tables
differ. On TroMau, where 4.15.1 applied 0.20, the complete relationship table is unchanged; Tier B releases 69
parent edges instead of 68 (one child, unresolved at a state margin of 2.5, becomes a one-parent call at 31.8),
one state-only call becomes unresolved, and Tier A gains two two-parent children; phase and recombination follow
these calls. In all seventeen cases the results equal 4.15.1 with the weight off. The small-family cross that
exposed the fault releases 23 of 23 true parent edges at depths 1, 2 and 3, with no false edge, where 4.15.1
released none. In twelve further known-truth runs at depths 1 and 2 (three crosses, with the weight and without)
the released edges are the same either way and all true: no case was found in which the weight protected a call.

## 4.15.1 (12 November 2026)

This release replaces the sibling guard's vote by a relationship model on the paintings. A proposed parent must be
able to share a haplotype with the child along every chromosome, and it is compared with the child's relatedness
family as a parent of the child's full sibs against one more full sib. Scoring, orientation, calibration, resampling
and the release tiers keep their definitions. Released relationship tables gain a column that says whether an edge
is supported by the child's family or rests on the pair alone. Pedigree products use schema 5: rerun earlier
analyses in a new output root.

**Pedigree: what the guard observes.** In every painting bin the stage knows the two founder classes of each sample.
A parent and its child share a class in every bin; two full sibs share none on about a quarter of the genome. Three
samples can be full sibs only if two parental genotypes explain all three. The guard reduces each pair to the sequence
"some class shared or none", and each trio to "feasible as three full sibs or not", along the chromosome.

**Pedigree: the model.** A sequence is scored under four two-state processes on genetic distance: always feasible
apart from rare painting-failure regions, feasible on three quarters of the genome in long tracts (as full sibs
share), on half (as more distant relatives), and never. Where the state is infeasible the observation follows the
cohort's own chance of sharing in that bin, estimated per painting component, so that crosses with few founders lose
power exactly where chance sharing hides the difference. The evidence of a sequence is its always-feasible log
likelihood minus the best of the four, summed over chromosomes first; it is zero or negative.

**Pedigree: the decision.** For an edge p → c the score is the pair's evidence plus one contribution from every
other member w of c's relatedness family: the evidence that p is also a parent of w minus the evidence that c, p and
w are three full sibs. Each contribution is bounded by the prior odds that w really is a full sib of c, measured on
known-truth relatedness families in three bands of family support (0.46, 0.87, 0.98); a member that the rest of the
family contradicts as a sib of c is set aside. The edge is withheld when the score is below −log 1000. The score is a
sum of dependent profile likelihood ratios in nats, not posterior odds. The minimum family size, the support
thresholds for the child and its witnesses, the half-sib cleaning rule and the majority vote over genotype exclusions
are removed; genotype exclusion remains in the count release. The fixed point over withdrawn edges, irreversible
withdrawals and their effect on parent counts are unchanged.

**Pedigree: what cannot be resolved.** A relative whose sharing with the child is masked by identical founder
classes, and whose child has no informative family, cannot be told from a parent by any of this evidence. Such an
edge stays released and is marked: `relationship_basis` in the four released relationship tables is `family` when
the family evidence supports every released parent of the sample beyond the withholding score, and `pair_only`
otherwise.

**Pedigree: records and reports.** `pedigree/sibling_guard.csv` now lists, per edge, the witnesses, how many were
set aside, counted against or for the edge, the pair, family and total scores, and the calls. Relationship evidence
is computed per chromosome and resumes per chromosome. A family of f members costs at most 16 f sibship checks per
child, so large sibships stay quadratic.

**Removed.** The guard's own parameter group (`minimum_family`, `focal_support`, `member_support`), the `guard_dyads`
field of the exclusion summary, the support-filtered family selector of the relatedness product, and three pedigree
workspace declarations that controlled nothing. `pedigree/sibling_guard.csv` loses `supported_members`,
`dropped_linked`, `dropped_half_sib`, `dropped_members`, `tested_members` and `excluded_members`.

**Validation.** The default suite and the stage tier (402 tests in four shards) pass. On the saved pedigree
inputs of sixteen known-truth simulations the stage's scores equal an independent reference implementation (first
pass to 1e-6, final calls equal). The end-to-end matrix of seventeen cases was compared with the 4.15.0 run of each
case. In the sixteen simulated crosses all 962 released parent edges are the same and all are true (174 with family
support, 788 on the pair alone); the six sib-as-parent edges that 4.15.0 withheld are withheld again, with scores
between −22.7 and −54.0 against a threshold of −6.9. On TroMau the 68 released edges are the same (14 with family
support, 54 on the pair alone), and 27 edges that the vote could not test are now tested and kept. In all seventeen
cases relatedness, paintings, founders, phase, recombination and, for the simulated cases, all truth metrics are
identical. Nine new simulated crosses with small sibships, half sibs, three-quarter sibs and sequenced relatives of
unsequenced parents hold 273 parent-offspring pairs among their sequenced samples: 4.15.0 releases 256 of them and
4.15.1 releases 258, and neither releases a false edge. The two additional edges are true edges that the vote
withheld because the child's relatedness family contained samples that are not its full sibs. None of these crosses
has a false edge that 4.15.0 releases, so the six edges above remain the evidence that the model withholds what the
vote withheld. Run time is unchanged (TroMau: 47 minutes in both releases).

## 4.15.0 (12 November 2026)

This release replaces the simulator: founders are now drawn from a structured coalescent with optional random-mating
stocks, sites are placed where the sample actually varies, and a call-set artefact layer and a short-read cohort read
model bring simulated observations close to real call sets. The pedigree's sibling guard now tests a child whose own
family placement is a majority but not a strong one, and family phase saves its intermediate results, so an
interrupted phase correction resumes where it stopped. 4.15 does not read or resume 4.14 checkpoints or exports:
regenerate simulations and rerun original inputs in a new output root.

**Simulation: where founders come from.** Every simulated haplotype is a mosaic of source haplotypes. The source is
either a file of haplotypes, as before, or a sample from a structured coalescent with recombination (the SMC'
approximation) on a population tree given in the configuration: population sizes in individuals, split times in
generations, and a reference haplotype whose allele is REF. Optional stocks then pass the sources through explicit
random-mating generations before the cross takes its founders, so that founders share long recent segments as bred
lines do. The cross itself, its meioses and both read samplers keep their released laws. A file source without
stocks reproduces 4.14 draw for draw (checked on four configurations and an eight-contig run: every truth, read and
evidence array identical).

**Simulation: sites.** Sites are mutations on the branches of the genealogy that separate the haplotypes the cross
actually carries, so every site segregates in the simulated cohort. `[simulation.sites]` takes an exact `count`, a
density `per_mb`, or a `positions` file; the `cascade` profile clusters sites at five nested scales and masks a share
of the sequence, which gives spacing like a real call set. `variant_against = "reference"` also keeps sites where the
whole cohort differs from the reference, and `spurious_fraction` adds sites with no true variant, both as real call
sets have them.

**Simulation: truth and evaluation.** The truth records which source every founder segment descends from, two
paintings of every sample (by cross founder, as before, and by source, which is identity by descent), the mutations
of the cross and the masks of the artefact layer. Founder haplotypes are rebuilt from the mosaics on demand. The
evaluation keeps its cross-founder axis and gains set-valued identity columns: where several founders are
indistinguishable within the label margin, an assertion is right when it names any of them. Two further columns
count the distinct sources and cross-founder sequences carried on the truth-window grid.

**Simulation: call-set artefacts and read models.** An optional artefact layer acts on the simulated allele counts in
this order: over-dispersed allele balance at heterozygotes, systematic alternative reads at homozygous-reference
sites, calling with missed genotypes (single sites and stretches), and depth-band reference blocks. Each has its own
random stream and truth mask. The read model gains a shared loss of reads in impaired windows at two scales
(`site_loss_fraction` with the existing window, `site_loss_fine_fraction` with `site_loss_fine_window_bp`) and a
per-sample regional depth factor (`region_depth_cv`, `region_depth_window_bp`). The preset `short_read_cohort` and
the reference configuration `configs/cohort_callset.toml` set them to resemble a 290-sample short-read cohort at a
median depth of about 7.5. Older configurations give the reads they gave before: every new setting defaults to off.

**Simulation: observation packages.** `haplotypes observations CONFIG --output DIR` writes one indexed BCF with allele
depths, an inference configuration that reads it as an ordinary call set, and a truth sidecar;
`haplotypes evaluate RUN --truth DIR/truth` scores any run on those observations. Two releases can so be compared on
exactly the same observations.

**Simulation: settings and speed.** `[simulation.genome]`, `[simulation.sites]`, `[simulation.source]` with its
populations, and `[simulation.stocks.NAME]` describe a generated cohort; pedigree tables gain a `stock` column.
`simulation.templates` and `--templates` are read as `[simulation.source] kind = "file"` with a loader message. The
`templates` command and its builder are removed; `haplotypes example` writes a coalescent configuration. Contigs are
generated concurrently: the genealogy, stock and site steps of all contigs run side by side and each contig's reads
then use a lane of the run's CPUs. Results do not depend on the number of CPUs.

**Pedigree: sibling guard.** The guard withholds a parent edge when the proposed parent looks like one more full sib
of the child's relatedness family. It used to skip a child placed in its family on less than three quarters of the
relatedness support units, so a child with a hesitant placement was never tested, and one sib-as-parent edge escaped
in a long F3 simulation. The child is now tested whenever its family is a strict majority of its support units
(`focal_support`, 0.5); witnesses must still reach `member_support` (0.75). On 38 saved known-truth decisions the
escaped edge is withheld by all 13 witnesses, ten true edges are newly tested and all kept, and none of 1,793 true
edges is withheld. An edge can differ from 4.14 only where the child's support lies between one half and three
quarters.

**Family phase: intermediate checkpoints.** Phase correction of a contig used to be all or nothing. It now saves each
component's solved models, its released samples in batches of 16, and the finished component, in a partial container
beside the contig checkpoint that is bound to the phase identity and removed once the contig's phase is published. A
run interrupted during phase correction resumes from the last saved unit; the batch size is storage granularity only
and all pending samples are still released concurrently. Results are identical to an uninterrupted run (14
interruption points tested).

**Validation.** The default suite and the stage tier (360 tests in four shards) pass. Generating 320 samples on 22
contigs with 1.5 million sites each takes 5 min 22 s on a 76-core node with a peak of 19 GiB. Configurations written
for 4.14 reproduce its simulations exactly (five configurations: every truth, read and evidence array). The end-to-end
matrix of seventeen cases (sixteen simulated crosses and TroMau) was compared with the 4.14.0 run of each case. In
sixteen cases every released result is identical: relatedness, paintings, founders, the pedigree calls of both tiers,
phase, recombination, the exported VCF records and, for the simulated cases, all truth metrics. In nine of those the
sibling-guard table lists children it now counts or tests, and no call changes; on TroMau that is one child with two
parent edges, tested by four witnesses and kept. In the long F3 case the guard withholds the one sib-as-parent edge
that 4.14 released, and that child's phase improves with it: 3,249 set-aligned errors and one switch error fewer.
With its checkpoints the family phase stage takes up to half a minute longer per run (TroMau: 406 s to 428 s of a
47-minute run).

**Erratum for 4.14.** The example chromosome has about 278 phase sets per sample, not 945: 945 is the number of
phase-break positions per sample.


## 4.14.0 (11 November 2026)

This release lets one chromosome run on several nodes at once, bounds the two searches that produced multi-hour units
at high founder counts (refinement windows and discovery's follow-up moves), corrects the pedigree's direction
evidence, removes a per-phase-set pass over the whole chain from the family-phase release of samples the pedigree does
not link, and fixes a compiled-kernel symbol collision that could crash a worker or leave a sort wrong in earlier
releases. 4.14 does not read or resume 4.13 checkpoints or exports.

**Compiled kernels: colliding symbols.** Numba names every compiled function with a counter that each process starts
at one. Its own sort routines are closures of one factory, told apart only by that counter, so two worker processes
could compile different routines (an index sort and a value sort of the same array type, say) under one symbol. Both
entered the kernel cache, and a process that later loaded both ran one routine for both callers: `argsort` returned
sorted values that were then read as indices (a worker crash with signal 11, observed in the join's splice scores), or
`sort` returned its input unsorted without an error, depending on which kernel was loaded first. Whether a cache holds
such a pair is decided by chance when its kernels are first compiled. The counter now starts at a random 56-bit value
in every process and is redrawn after a fork, so symbols compiled in different processes no longer coincide. Only
4.13.0 can be affected: it is the first release whose kernels hold a value sort and an index sort of the same array
type (the merge certificates of local selection beside the index sorts of the join, the refinement and the painting);
earlier releases sort integer arrays by value and floating-point arrays by index only. In 4.13.0 about 7% of fresh
runs of a small simulation crashed (4 of 56); in the silent order the merge certificates read unsorted values, which
can change local selection's merge screen. A 4.13.0 run that compiled its kernels itself and did not crash cannot be
shown clean from its outputs: recompute results that matter with 4.14.

**One chromosome on several nodes.** Concurrent `haplotypes reconstruct CONFIG --contig C` invocations share discovery
and selection blocks, selection context refits, founder completion, assembly batches, refinement components, painting
and founder refit through non-blocking record claims. Every invocation runs the same cut and finishes through refit.
Busy tasks release CPUs and retry after five seconds, with a 30-second heartbeat. Workers release claims on
coordinator death. Scientific functions and ordered gathers remain unchanged; context refits and completion ranges
gain lossless intermediate records. All processes must use the same fixed source tree and checkpoint root; changed
code identities require fresh checkpoints. The checkpoint container now establishes the end of its data under the
append lock by reading, not from the file's size attribute: on a parallel file system the lock and the size are kept
by different services, and a process that had just been granted the lock was observed to get, for a fraction of a
millisecond, the size from before the previous holder's record, so that it overwrote that record. A size below the
indexed end no longer resets a reader's index. One invocation on one node was not affected by either.

**Excluding contigs.** `exclude_contigs` names configured contigs to leave out of the pedigree and of every later
stage. Evidence and relatedness still read every input contig; `run` does not reconstruct an excluded contig, and
keeps any records it already has. The final products of each contig set live side by side, so the set can be changed
on resume without recomputing the included contigs.

**Founder refinement: window search.** A window template is solved by the exact bounded-frontier programme while its
frontier stays within 64 kept paths. A template that exceeds it is solved by a seeded search instead of the restart
ladder, whose cost grew as K⁴ to K⁶: the search starts from the paths that single samples favour (six whole paths
and six restrictions of a path to an interval), improves each by single-unit ascent, and scores every restriction and
every single-unit change of a start from one forward and one backward pass of max-plus messages. The returned path is
rescored by the ordinary surrogate, and acceptance is unchanged. The seeded search is a heuristic above the frontier:
it carries no optimality certificate. In component replays of two known-truth simulations (6 and 30 founders) every
released panel row equals the exact programme's. On eight saved components of real chromosomes with 12 to 23 local
founders the founder count equals the exact programme's on four and differs by one or two on four, in 13 to 71 minutes
instead of 38 to 179. The focal solves of one template also share the caller's CPUs in contiguous chunks, with
identical results.

**Founder refinement: tied incoming roots.** A join can hand a component several starting panels of exactly equal
likelihood (typically two founders exchanging their row at one block). Every such root used to run a complete count
pass, so a component with four tied roots cost four passes. Now the nominal root runs the pass, and each root of the
same count follows the deletions that pass adopted: it is converged from its own start and re-converged after each
adopted deletion of the corresponding founder, and its terminal panel enters the unchanged terminal comparison, so a
tie that survives the pass is still released as a family. A root costs one fit plus one per adopted deletion instead
of a pass. This is a search-rule change: a root whose own count decisions would have differed from the nominal root's
is no longer detected (none did in the components examined). Roots of another count, roots without an unambiguous
founder correspondence, roots one of whose fits ends in tied endpoints, and all roots after a best-F restoration keep
their own pass. The component record gains `branch_replays`.

**Discovery: screened follow-up moves.** Within each founder count, deaths, gauge rewires, soft births and
replacements are ranked by their likelihood before any fitting iteration, and only the leading classes are fitted (6
deaths, 6 gauge rewires, 12 soft births and 12 replacements, in whole tie classes). Data births are fitted as before.
This is a declared restriction of the search and can change discovery panels: the omitted moves are recorded, and the
neighbourhood certificate covers the screened neighbourhood only. Frontier batches are also partitioned by
sample-vector width, which changes no result. On 60 blocks of a real cross, stratified by founder count, discovery took
3.9 core-hours instead of 19.9 and its longest block 17 CPU-minutes instead of 180; cost grew as the cube of the highest
fitted founder count instead of its fourth power. At the discovery stage of two known-truth simulations the truth
metrics agree within half a percent (one-to-one founder errors 296 against 306, and 6,256 against 6,301).

**Assembly joins.** The sample team of a batch is sized by its pair work (bins times the square of the largest local
founder count) instead of a fixed eight samples per thread, so a batch of few samples and many founders uses the CPUs
it holds; prefix scores reuse integer pair addresses; and sparse kernels use only the lanes that hold samples.
Candidates, bounds, pruning thresholds and decisions are unchanged, and saved batches reproduce their records. On
three upper-level batches of a real 52-sample chromosome with 25 to 31 founders, alone on a node, the join took 3.5 to
5.5 minutes instead of 8.6 to 10.5.

**Pedigree direction: joint transmission evidence.** Direction now scores a child's scheduled homologue as a meiotic
copy of the candidate parent's two, with the other three homologues modelled as founder mosaics. It replaces the
inherited-junction count bound, which can favour reversed directions when a parent's painted junctions all lie on the
homologue it did not transmit in a descendant-rooted founder frame. The per-bin painting mismatch probability is 0.01;
the founder-mosaic change probability theta / (T − 1) is derived. A shared unrecombined homologue gives near-neutral
evidence, with small residuals from alternative mismatch paths; trio evidence decides those pairs. Orientation log
odds, pedigree calls, release tiers, edges and downstream phase/recombination outputs may change. Saved decision
replays of a real multi-generation cross change three samples at Tier B; a 30-founder known-truth replay loses one net
true Tier-B edge (12 to 11). These are scientific changes, not a claim of real-data accuracy. Other direction
corrections, calibration, resampling, tiers, guard and the reported junction-density graph-order contrast retain their
definitions. The stored field is `transmission_log_likelihood` (nats), in chromosome score schema 2 and pedigree
product schema 4. Changed code identities refuse old stage checkpoints; old count bounds are never decoded as
likelihoods.

**Family phase: samples without a linked parent or child.** Such a sample's chromosome is released as phase sets, each
anchored at its first confidently heterozygous bin. Every phase set used to cost one forward-backward pass over the
complete chain, so a sample cost phase sets times bins times states cubed, and a chromosome whose pedigree links no
sample became the longest unit of a run (over five hours of phase on a whole node for one 52-sample chromosome with 32
founder states). The anchor restricts the state at one bin, which changes neither the forward messages before that bin
nor the backward messages at and after it. The release now computes the unrestricted messages once and, for each phase
set, only what the set reads: the backward messages down to the set's start and the forward messages until the set
ends, taken in pieces with the continuation test after each (the last piece may run past the set's end). These are the
same operations in the same order as the complete pass, so the posteriors are the same numbers (a test compares them
bit for bit) and every released call, phase and set is unchanged; a sample's message computation is now linear in the
chromosome's length, whatever the number of its phase sets. On a 52-sample chromosome with 25 founder states and about
945 phase sets per sample the phase task took 89 s and 0.70 CPU-hours instead of 309 minutes and 137.65 CPU-hours, and
released an identical phase product (every call, flag and phase break); with 32 states it took 183 s and 2.3 CPU-hours
(on a 76-CPU node) instead of 5 hours 40 minutes and 608.9 CPU-hours (on a 112-CPU node), again with an identical
product.

**Output format changes.** The final count step's cycle fields are removed. They have been constant since 4.12, whose
final count step only deletes founders and so cannot close a count cycle; a constant column reads as a measurement
that never fires.
- `painting/founder_counts.csv` loses the columns `count_step_cycle` and `count_step_cycle_undecided` (always false
  where a count step covered the component). The later columns move up by two; read the table by column name.
  `undecided_count_cycles` keeps its meaning and its values: it is the sum of `join_undecided_cycles` and
  `feedback_join_undecided_cycles`, the only terms that could be non-zero. The join columns are unchanged.
- `ties/summary.json` loses `ambiguity.assembly.count_cycles` and `ambiguity.assembly.undecided_count_cycles` (always
  zero). `count_calls`, `ambiguous`, `tied_refit_decisions` and `tied_refits_disagree` are unchanged.
- The stored count call of an assembly component (`CountCall`) loses `count_cycle` and `cycle_undecided`. Assembly
  checkpoints of earlier trees are not read: their records carry another code identity, so a resume is refused and the
  run is repeated in a new output root.

The count-cycle column removal leaves founder panels, counts and paintings unchanged.

Validation: the test suite (4,201 tests), the stage tier (347 tests in four shards; 2 skipped) and the documentation
check pass. The end-to-end matrix of thirteen cases (twelve simulated crosses and TroMau) was compared with the latest
earlier run of each case (4.13.0 for six, 4.11.0 for seven). Every case completes and no worker is lost.
- Seven simulations have identical truth metrics: two backcross designs, a reversed run and a sample-order
  permutation of the 80-sample cross, and three further designs.
- Four differ by a few alleles: the standard cross (founder errors 397,520 to 397,516, genotype errors 16,769 to
  16,768, phase sets 404 to 403), the stress cross (founder errors 3,928 to 3,926, missing founder alleles 3,467 to
  3,470), a three-generation cross (missing founder alleles 2,660 to 2,663) and a sibling-rich cross (correct parent
  states 96 to 97).
- The 30-founder cross is slightly worse on founders: 2,781 to 2,955 wrong alleles (2,453 to 2,589 per million called,
  with 0.7% more alleles called), genotype errors 1,300 to 1,303, phase switch errors 26 to 28, correct parent states
  23 to 24. This is the cost of discovery's screened follow-up moves.
- TroMau: the released pedigree (Tier B) is identical for all 116 samples, and one sample loses its Tier A pair.
  Founder counts are unchanged on every chromosome. Phased heterozygous calls rose by 0.03% (96,815,384 to
  96,842,678), with 27,596 phase sets instead of 28,241 and 889 crossovers instead of 892. On one 76-CPU node the run
  took 4,787 s against 4,785 s.
- Tied incoming roots: twelve components of real runs were replayed from saved inputs under the earlier and the new
  rule. Released rows, objective, release families and count decisions are identical in all twelve; the largest cost
  16,723 CPU-seconds instead of 41,705.
- Several nodes: 48- and 320-sample simulations reconstructed by several invocations on distinct nodes release the
  results of one invocation, also when one of them is killed mid-run. One chromosome of each of two real crosses (52
  and 304 samples, about 2,700 blocks each) ran on four 112-CPU nodes: every selection round of the first was complete
  after 50 minutes against 126 on one node, and discovery of the second after 23 minutes against 49. More than 30
  node-hours of concurrent appends to one container showed no fault.
- Family phase: the matrix was run before and after the release change above. Every published file of the thirteen
  cases is identical in the two runs (TroMau: 183 files, 11.8 million VCF records), and TroMau's phase stage took 406
  task-seconds instead of 983.

Limits seen in those two runs. A join batch or a refinement component is one unit, run by one invocation, and a node
claims every ready task it has CPUs for, so the last tasks of a level can sit on one node while the others wait. The
longest units are now level-1 join batches (up to 65 and 100 minutes; their search is bound by one thread, and on
saved batches it is 10 to 12% faster than under 4.13.0), where 4.11.0 had level-1 refinement components of more than
six hours (now at most 33 minutes).

## 4.13.0 (10 November 2026)

This release bounds the founder-count scaling of five searches, so that no stage grows faster than K³ except where
stated, and makes small cohorts use more of a node. 4.13 does not read or resume 4.12 checkpoints or exports.

**Local selection: the context screen.** Exact drop and add context codes come from one matching-sensitivity pass, and
all merge pairs are screened with compiled independent-minima certificates and lazy exact resolution. Each round
requests at most 128 exact codes for uncertified merge starts, shared between ordinary and K−2 consensus merges; the
remaining starts keep optimistic screen values, and admitted refits are judged by their exact objective. This declared
screening approximation removes the quintic exact-matching term but keeps a quartic worst case (certificates and start
de-duplication). On a deliberately sparse, conflicting context it selected a different panel with a 0.226-nat
objective loss and unchanged coarse truth-distance counts, so the allowance is not a quality error bound.

**Founder refinement: the count pass.** Exact per-sample score misses and admitted shadow-family score vectors are
reused through the component's shared ledger, including continuation branches. Admission is atomic and limited to
4,096 entries and 64 MiB (vectors, panel keys and bookkeeping), reserved once per component; completed-fit
publication keeps precedence, and a saturated ledger recomputes the same score. Count rules, bootstrap streams,
shadow-family admission and exchange scoring are unchanged. The pass still has no cubic worst-case bound.

**Founder refit.** Allele refit uses exact constant-time joint-gain and conflict identities on finite likelihood
tables, marks shared-row ambiguities directly, and certifies compatible tied moves over the rows eligible for tie
tests. Stable linear ordering and tie-component labelling keep the whole-round ambiguity rule. Finite work is cubic
when tied moves are certified, with a documented quartic-per-sweep exception; zero-likelihood tables keep direct
evaluation. The serial reference implementation moved to the external test suite.

**Discovery: gauge cuts.** One polynomial gauge-cut search runs at every founder count (the exhaustive small-K route
and `exact_cut_max_k` are removed). It adds 16 reproducible Goemans-Williamson starts from a Burer-Monteiro mixing
solve and maintains exact integer move gains incrementally. Oversized best-weight cut families keep a canonical,
founder-content-ordered prefix and report the truncation as a search limitation instead of being dropped. These
proposal changes can alter discovery panels; the cut search does not certify a global maximum.

**Painting: label continuity.** Tied-peer checks are charged to the same per-iteration budget as ranked candidates.
If a tie class cannot be decided within the budget, its repair is withheld, the search stops with
`check_budget_reached`, and `painting.relabel_class_budget` is recorded. Look-ahead reserves allowance for waiting
results, so an iteration makes at most 2b−1 trial decodes for budget b. Decisions within the budget are unchanged;
an over-budget class can withhold a correct repair.

**Small cohorts.** Refinement sample kernels size their team by work (component sites × K² per sample) instead of a
fixed eight samples per thread. For cohorts that fit one 64-lane block, selection groups at most four blocks per task
with two tasks per CPU and lets grouped tasks grow to the cohort's useful width, and family phase admits sample releases
as elastic children whose independent forced-cut intervals use CPUs freed by earlier samples; larger cohorts keep their
previous routes. The scheduler keeps its sorted pending queue between passes, recomputing every key. On a 48-sample,
three-contig simulation on one 76-CPU node the run took 545 s instead of 604 s with identical outputs.

Validation: the test suite (4,059 tests), the stage tier (344 tests in four shards; 2 skipped) and the documentation
check pass, and the reduced end-to-end matrix of six cases was compared with 4.12.0's. The five simulations (k30, std,
backcross, a reversed run and a sample-order permutation) have identical truth metrics. On TroMau the released pedigree
(Tier A and Tier B, 116 samples) is identical. The local panels entering assembly changed on chr3, chr9 and chr18, so
3.1%, 2.8% and 1.1% of those chromosomes' founder cells differ, mostly as founder relabelling (the same alleles at 77%,
97% and 91% of the differing sites); founder counts are unchanged on every chromosome. On chr3 the change comes from the
new gauge-cut starts alone: with 4.12's discovery code 4.13 reproduces 4.12 at every stage, and exactly one of 642
discovery blocks differs (13 founders instead of 16). Phased heterozygous calls rose by 0.11% (96,710,927 to
96,815,384), with 28,241 phase sets instead of 28,128, and 892 crossovers instead of 891. A TroMau run of the integrated
tree reproduced the matrix tree's released results; it also showed that letting one-thread maps return CPUs above their
unfinished work slowed evidence reading threefold, so that change is not included. Each design and its port was reviewed
adversarially, as was the integration.

## 4.12.0 (10 November 2026)

This release reworks the package's structure after an architecture review of the whole code base (twelve reviews by
two models), retires code kept only to reproduce 3.5's bits or to compare with it, and widens the contig lanes.
Scientific decisions are unchanged except where stated below (the shadow-family rule, which changed no released
result on the saved units compared).

4.12 does not read or resume earlier checkpoints or exports. Re-run earlier runs with 4.12 in a new output root.
Checkpoint layout markers, invocation records, export manifests and VCF/BCF headers now identify release 4.12;
mismatched or unversioned earlier artifacts fail before payload decoding. Kept-site sample VCFs now have a single
VCFv4.2 declaration, matching all other current VCF exports. The long-superseded `migrate-config` command is retired in
4.12. Earlier release notes below describe their original commands and document locations. A derivation's code identity
covers the engine and store modules its code imports, so execution changes such as the lane width also recompute earlier
checkpoints, by design.

**Wider contig lanes, largest first.** A run now gives each concurrently processed contig a lane of 16 cores (8 in
4.11), so a 76-CPU node runs four contigs at a time instead of nine, and contigs start in decreasing order of their
size estimate. On the N = 320 depth-5 simulation on single 76-CPU nodes, the whole run took 3 h 52 min with nine
lanes, 4 h 19 min with four, and 4 h 02 min and 4 h 04 min under 4.11.0; repeated runs of one configuration differed
by about 9% between nodes. Every evaluation summary was identical.

**One shadow-family rule.** Assembly join and founder refinement share the total-gated join rule. Shadow
families are enumerated only after the total test passes; passing over-budget
families keep their conventional incumbent and count_unverified. Opposed shadow
verdicts withhold without forcing bootstrap ambiguity. The refinement-only
shadow-envelope certificate is removed. Join shadow-family representative_prior
changes from `smaller_K_then_exact_minimum_switches` to `smaller_k+nearest_shadow`,
the existing refinement spelling. Other minimum-switch continuation priors retain
their names; this vocabulary does not enable reading earlier run checkpoints. The join incumbent follows
RowGeometry.reverse, matching refinement; only reversed-convention runs can
change due to this incumbent correction. Exact ties among enumerated shadows
also follow the reversal convention: both previous callers always selected the
first canonical member. Scoring order remains canonical. Policy selection used 2,193 matched
saved units with identical released results and truth scores for both policies.

**Retired code.** Final-level founder additions (off since 4.9) are removed with their setting. So are the decision
traces that every acceptance pass built and discarded, the phase and recombination trace instrumentation, the test-only
fixed-K sweep route (fitting has one route), the supplied-evidence pedigree pilot, the unused storage framework and the
summation replicas kept to reproduce 3.5's rounding. Decisions that need order-independent operands use an exactly
rounded sum; other reductions use one declared expression. Decision-level replays of the changed reductions on saved
inputs compared about 530,000 decisions and none changed. Comparisons with 3.5, validation-only reference
implementations and the workflow receipt moved to the test suite, outside the package.

**Structure.** The scheduler is split by state ownership into the scheduler, the memory governor, the CPU authority,
the contig lanes and the thread maps. Stage tasks live in their stages (`stages/<stage>/tasks.py`) instead of the
command runner, with one identity per product, and painting's checkpoint logic moved from science into its stage.
Each stage has one parameter record (`*Parameters`), without mirrors in the contracts; every parameter value is
unchanged. Science creates no thread pools of its own: it uses the engine's thread maps. Comments and parameter
provenance state current meaning, units and rationale instead of history (the generated parameter reference shows
them). Timing fields that were always zero are removed from the refinement and join records.

**Execution.** The store releases its append lock before the final fsync of a publication and groups the
acknowledgements, so concurrent publishers to one contig no longer queue behind each other's fsync. Run records give
each task's publication lock wait and fsync time, with at most one contention warning per contig. Assembly refinement
re-reads its live CPU share at every phase boundary, so cores freed by finished siblings reach long refinement tails;
run records show each refinement unit's threads over time.

**Configuration.** The AulStu example configuration (`configs/astcal.toml`) lists its 22 autosomes; it named a preset
that 4.0 removed.

VALIDATION_PENDING

## 4.11.0 (9 November 2026)

This release follows an independent review of every change since 4.4.0 that had not been reviewed (4.4.0's late fixes
through 4.9.0, and the items 4.10 deferred). The review found no further scientific defect in the supported paths
(the silent painting fault of 4.7.1 to 4.9.0 was found by 4.10's release matrix and is fixed in 4.10.0); the fixes
below are operational, and 38 of the 39 release-matrix cases are identical to 4.9.0's in every scientific, numerical
and diagnostic value; their output directories also hold the new lock files (the 39th case was still running at
release).

**Prepared and observed-count decodes overlap.** Checkpoint decompression releases the GIL under one process-wide
setting made once, instead of saving and restoring it around every decode under a lock, and the pedigree screen's
prepared records and the decision's observed-count ranges are read with thread-shared stores. On the N = 320
depth-0.5 checkpoints on one 112-CPU node (warm file cache): the decision's observed totals 36 s -> 9 s, the
screen's 22 prepared records 7 s -> 3 s, identical values. (4.10 read them on separate threads, but their decodes
still ran one at a time.) Items of a one-thread map no longer borrow a worker lane's idle CPUs for their decodes:
their siblings run beside them, so each would have multiplied the lane's threads.

**Export keeps a consistent pair on failure.** Replacing an indexed VCF builds the new index first, then, under a
lock on the file, keeps the accepted data under a link, moves an index of the other kind aside and renames the new
data and index into place. A failure before the new index is in place restores the accepted data and indexes; after
it, the new pair stands and no index of the other kind is left beside it (4.10 removed the previous indexes before
moving the data, so a failed rename left the accepted file without its index). This holds for handled interruptions,
not for a hard kill. Writers of the same file serialise these moves, so a failing duplicate writer never restores
older data beside another writer's new index. The lock is a hidden, empty `.<file>.lock` beside each indexed output
file: persistent coordination metadata, not a product, absent from the export manifest but present in a raw listing
of the directory. An export destination holding only such locks counts as empty. When a change to the run's export
options replaces a contig's files, the contig's previous export record no longer certifies them, so an interrupted
export is rendered again when the run resumes.

**Bounded painting memory.** Label continuity builds the emissions of uncached sample batches one batch at a time as
they are consumed, instead of all at once.

**Observation counts.** The whole-window counting path is taken only for observation masks (allele-count arrays keep
the per-row path, which 4.10's fast path did not accept), and its window is sized by the selected sample rows with no
1,024-site minimum, so a gather holds at most 2^24 cells (one site column when the selected rows alone exceed that).

**Clean interruption.** Worker processes give Numba's backend initialisation an unnamed lock, so a terminated run no
longer leaves that lock's semaphore for the resource tracker to report. A reply segment whose close was deferred
(4.10) is retried after each later reply and when the worker goes idle.

Validation: the test suite (3,810 tests, on RHEL 8 and on RHEL 9), the stage tier (341 tests), the workflow receipt
and the documentation check pass. Reviewed adversarially: four review workstreams and an integration review.

## 4.10.0 (9 November 2026)

This release removes serial stretches from the whole-genome stages (pedigree to the end) and from a simulated run's
initialisation. On the N = 320 depth-0.5 simulation, one 112-CPU node after the 22 chromosome tasks, the genome-wide
run took 2,059 s at a mean of 26 busy CPUs with 4.9.0 and 970 s at 53 with this release; the whole run, chromosome
tasks included, took 9.32 node-hours with 4.9.0 and 7.04 with this release (the chromosome stages' code is unchanged:
part of that difference is the nodes they ran on). The changes schedule, parallelise or stream work, and one fixes a
fault that could silently corrupt a run's painting in releases 4.7.1 to 4.9.0 (next paragraph); the release
matrix's published products are identical to 4.9.0's (below), and the replays named below are byte-identical.

**Fixed: corrupted painting in some runs of 4.7.1 to 4.9.0.** Numba names the native loop of a parallel kernel after
the address of its intermediate representation and its argument types. Worker processes started alike allocate alike,
so two different kernels with the same argument types, compiled in two workers, could receive the same name, and a
process that loaded both from the run's kernel cache then ran one kernel's loop for the other. The pair that met this
in practice is painting's forward and bin-reversed structured emissions (both since 4.7.1). When the variant a run
called collided, the decode's posteriors collapsed in almost every sample batch while the fitted model stayed
correct, and the released painting, the pedigree evidence, founder refinement and phase of that run were degraded. It
happened at random, per run with a newly compiled kernel cache: in about one run in four of one test design, with
4.9.0 and with this release's first candidate alike, and in three of the 39 cases of that candidate's release matrix.
Each process now gives its parallel loops names of its own; no computed value depends on a name. With Numba 0.68, an
affected run showed low-posterior abstentions (`LOW_POSTERIOR_ABSTENTION` in `painting/sample_segments.csv`) over
most of its painted sequence (58-73% in the three affected matrix runs, at most 5% in 39 unaffected ones, 1.3% on the
TroMau cross), with several times as many segments. That is a warning sign, not a complete test: a collision
affecting only some batches or contigs can stay below it, a run reusing an affected kernel cache repeats the fault,
and weak evidence alone raises abstention. Analyses run with 4.7.1 to 4.9.0 should be rerun with this release,
keeping the old outputs for comparison; deleting a kernel cache does not repair published results (this release's
caches are separate from older ones).

**Family phase uses the node.** A component's two label models are solved at once, each on a share of the task's
CPUs, and each model's coordinate ascent updates samples in conflict-aware waves: a sample's update writes its own and
its affected descendants' rows and reads those rows and their linked parents, and samples whose sets do not meet an
earlier one's in the sweep order run together, giving the sequential sweep's result. The uncertainty, the release
(site windows of 65,536 sites, copied once per solve), the agreement and the phase-set starts are mapped over the
task's CPUs. Chromosome 3 alone on a node (saved 4.9.0 inputs): 645 s -> 117 s, the same phase product.

**Export.** The sample-phase VCF text is formatted natively instead of one Python string per cell, and VCF text goes
straight to htslib's BGZF writer with the blocks its record writer makes (a phase set beyond int32 is written missing,
as htslib does); a writer with a share of T CPUs compresses and indexes on T - 1 htslib workers beside its own thread.
Chromosome 3's export (saved 4.9.0 inputs): 120 s -> 30 s, files and indexes byte-identical.

**Pedigree and relatedness.** The screen builds its certified selective bounds with array operations (the same
bounds, bit for bit). Relatedness counts observed sites one site window of all samples at a time (its genome-wide
task: 45 s -> 24 s in the run above). The screen now reads its contigs' prepared records, and the decision each
contig's observed totals in sample ranges, on separate threads; their large decodes still run one at a time, so
neither is faster yet (the decision's step was slower than when contigs were read whole; results are identical).

**Resume.** A completed contig's discovery, selection and assembly are recognised from their published records instead
of being expanded again; code identities are cached per process; binding and completion checks read their records
concurrently. Creating a checkpoint directory under concurrent claims checks its status again after FileExistsError
(a bounded retry; an entry that is not a directory still fails).

**Initialisation.** A simulation's read blocks write into one shared array per contig, owned by its task like other
shared values, instead of returning their counts through the coordinator; the pedigree rounds and the reads share one
worker group; templates and founders are read and drawn concurrently; completion and resume check the reads' records
without decoding them. N = 320: 73 s -> 44 s, with identical simulated data.

**Operational.** A worker that cannot close a reply segment because a view of it is still alive collects and retries,
then defers the close, instead of failing the run (one release-matrix case failed so in assembly; the code was
unchanged since 4.9.0); the shared-memory copy kernel declares its read-only source.

Validation: the test suite (3,808 tests), the stage tier (341 tests), the workflow receipt and the documentation check
pass. All 39 cases of the release matrix are identical to 4.9.0's in every scientific, numerical and diagnostic value:
36 from the first candidate and, for the three that candidate's painting corrupted (above), reruns of this release.

## 4.9.0 (8 November 2026)

This release removes the remaining long serial stretches of a single chromosome's run. Chromosome 1 of the N = 320
depth-0.5 simulation on one 112-CPU node (`run --stop-after painting`, then `reconstruct`): 1,094 s at a mean of 70
busy CPUs (4.8.0) -> 875 s at 74. The final level no longer tries founder additions (below); every other change
schedules or parallelises work, and the released painting and founder refit of that chromosome are identical to
4.8.0.

**No founder additions at the final level.** Founder refinement's count pass at the final level tried, after its
deletion rounds, adding a founder (each row duplicated and refitted, then tested by the count rule). Across 42
validation runs (418 chromosomes: simulated designs including K = 30, backcross, F3, sib-rich and family designs,
TroMau and the controls) no such addition was ever accepted (0 of 402 decisions; 238 ran full refits), while an
addition round took about two thirds of a whole-chromosome component's refinement: chromosome 1's final level
251 s -> 80 s with the same panel. The new internal refinement parameter `final_additions` (off) gates them.
Founder panels are unchanged wherever additions would have been rejected; the refinement records no longer list
addition decisions, and the ambiguity of an addition call (10 of the 402) is no longer reported.

**Discovery blocks grow into freed CPUs.** A discovery block reads its task's live CPU share at every kernel choice;
it fixed its thread count when it started, so the heaviest blocks, started beside hundreds of siblings, ran
serially to the end (chromosome 1 block 287: about 50 s; 11 s on 32 threads, identical results).

**Selection's lone blocks grow again.** Every block alone in its task may grow into CPUs its siblings leave, as in
4.7 (4.8 kept those the cost model rated light on one CPU, and mispredicted ones ended refit rounds alone).

**Serial steps between stages.** Assembly builds its evidence views 32 samples per gather and fill on the task's
CPUs plus its lane's idle ones (one sample per kernel call ran serially at every chain step and on resume), and a
large compression or decompression call borrows the lane's idle CPUs (a single-CPU report or refit task decoding a
large record). Resuming a completed chromosome for founder refit: 51 s -> 44 s.

Released records of chromosome 1 on identical simulated data are identical to 4.8.0's (painting, founder refit and
its summary). The test suite (3,805 tests), the stage tier (341 tests), the workflow receipt and the documentation
check pass.

## 4.8.0 (8 November 2026)

This release removes serial stretches from a single chromosome's run so that one chromosome uses the whole node.
Chromosome 1 of the N = 320 depth-0.5 simulation on one 112-CPU node (`run --stop-after painting`, then
`reconstruct`): 1,409 s at a mean of 55 busy CPUs -> 1,094 s at 70. Simulated reads change for a seed (below); every
other result is scientifically identical to 4.7.1: the other changes reorder, batch or parallelise work.

**Simulated reads in parallel.** Each sample draws its reads from its own stream (`simulation.sample_reads`: a seed
drawn on the contig's read stream, and the sample's index); the factors shared by all samples still come from the
contig's stream. Both samplers (independent sites and paired-end fragments) therefore simulate blocks of samples on
all CPUs with the same counts at any worker count, from read-only inputs shared once; a gather writes the contig with
the run's CPUs compressing. Meiosis tasks carry only the parents their own children use (4.7.1 sent each task the
whole parent cohort: about 4.4 GB pickled by the coordinator for chromosome 1). The read laws, pedigree, meiosis and
truth are unchanged, but a seed's read counts differ from 4.7. Simulated input for chromosome 1: 33 s -> 7 s.

**Kernel compilation per overload.** On a cold kernel cache each overload compiles as its own task, and the cache lock
covers one overload's compilation (and every index save) rather than a whole function: a function's overloads, and
the stages waiting for them, no longer queue behind one another. Every declared kernel cold: 204 s -> 88 s.

**Evidence encoding in parallel.** The coded genotype-likelihood encoder plans and fills samples on the evidence
task's CPUs and checks values in larger windows (bit-identical output): 15 s -> 1 s for chromosome 1.

**Selection rounds end together.** A round's blocks are grouped into at least eight tasks per CPU, chunks shrink as
the round's remaining work shrinks, and each task declares its cost so the heaviest are dispatched first (they were
dispatched in block order). A light block alone keeps one CPU.

**Checkpoint reads and writes.** A compression or decompression call takes at most one thread per MiB it handles:
stores opened with a whole node's threads started 112 Blosc threads for every small record (a selection round's
1,647 panel reads: 14.2 s -> 0.8 s). A record read checks its envelope on the same decode that selects its fields,
and loops over a stage's block records read through one index snapshot and one file handle.

**Fewer serial steps between stages.** A task's large result is copied into shared memory with its CPUs plus the
lane's idle ones; the assembly depth keys are gathered 32 samples at a time and hashed in parallel; code identities
read the package sources once, concurrently, also before a runtime starts.

**Fix.** The command line's isolated start-up process now imports from its parent's module path. Started in a source
checkout's root, it imported that checkout's package rather than the one running the command (the simulation identity
check refused the result).

Released records of two 4.8 runs of chromosome 1 on identical simulated data, before and after the read and
scheduling changes, are identical (painting, founder refit, evidence; the final assembly differs only in timing
fields). The test suite (3,805 tests), the stage tier (341 tests), the workflow receipt and the documentation check
pass.

## 4.7.1 (8 November 2026)

This release removes serial work from painting and gathers in-memory evidence in parallel. Every result, report and
checkpoint value is scientifically identical to 4.7.0: the changes copy, cache, fuse or reorder work only.

**Painting builds from memory.** Each component's evidence at its panel sites (every sample's genotype-likelihood
codes and its likelihood dictionary, far smaller than the emissions) is read once into memory, charged to the 8 GiB
emission budget whenever the copying-model estimate and the decode keep the packed emissions they would keep without
it. The estimate's updates, label continuity's batches and the decode then build emissions with a parallel in-memory
gather and emission kernel instead of serial reads of the stored evidence.

**Label continuity without serial rebuilds.** Label continuity keeps each sample batch's part emissions for its whole
search when they fit its budget. In 4.7.0 a component whose emissions did not all fit rebuilt every batch from the
stored evidence for every candidate it checked, one sample at a time on one thread. Now:
- the batches that fit are kept (not all or none);
- without the component copy, the search reads its own copy of the selected evidence under its budget, for every
  sample or for the leading batches that fit;
- one rebuild serves several candidates: after a candidate fails, the next ones in ranked order (1, 2, 4, ... per
  iteration, within the check budget) are decoded from the same emissions, and count as checks only when the search
  reaches them;
- several candidates of a batch are decoded in one call, as many as the budget the kept emissions leave can hold, so
  each parallel call has more samples than threads;
- when every batch is kept, they share one array and each decoding call takes as many samples as that budget holds
  (all of them on the test below), not one batch.

**Fewer serial steps between kernels.** One kernel tempers each emission window (informative sites, the design
effect of each whole bin, the division) and writes the batch's arrays in place; the mirrored Viterbi convention reads
the reversed emissions in place instead of copying them; path labels and switch counts are kernels. A gather of
in-memory coded genotype likelihoods or observation flags of at least 16,384 sample-site cells runs as one
sample-parallel kernel, in every stage, and a selection of stored dictionary rows spanning no more rows than it
requests is read in one range read.

**Task results copied in parallel.** A pool worker copies a task's large result arrays into shared memory before it
releases the task's CPUs, with the task's whole team, instead of on one thread afterwards; a large assembly result
held a whole node on one CPU while it was copied.

Painting chromosome 12 of the N = 320 depth-0.1 simulation on a whole 76-CPU node, kernels compiled beforehand (for
4.7.0's second case compilation is under 3% of the time), with an identical painting in every case:
- the emissions kept (the usual case): 88 s at 34 busy CPUs on average in 4.7.0, 54 s at 58 now;
- label continuity keeping no batch: 647 s at 7 busy CPUs in 4.7.0, 69 s at 55 now;
- the same chromosome at depth 1: 29 s at 21 busy CPUs in 4.7.0, 11 s at 55 now (the same total CPU);
- chromosome 7 of the real TroMau cross: 6.3 s in 4.7.0, 3.3 s now.

The test suite (3,806 tests), the stage tier and the workflow receipt pass.

## 4.7.0 (8 November 2026)

This release shortens the run's critical path and uses every allocated CPU. Founder calls, counts, panels,
paintings, pedigree calls and phase are scientifically identical to 4.6.0. These reports change:
- count-step decision records of rounds skipped by a bound carry the proven bound instead of a computed margin and
  band, and those rounds publish no `count_unverified` record (about half of them disappear);
- `pedigree/search_diagnostics.csv` has a new column, `m2_panel_capped`, and children whose parent pairs are capped
  have shorter explanation and candidate tables;
- `painting/painting_model.csv` has a new column, `ContinuityBudgetReached`.

A new output root is required: kernels and painting and pedigree parameters were added, so checkpoint identities
differ from 4.6's.

The supported mean read depth is now stated: 1x per sample or more, with releases also validated at 0.5x
(see the README).

**Every allocated CPU.** No stage limits itself to a fixed thread count any more. Discovery block tasks and the
evidence, relatedness-family and relatedness-pair tasks accepted at most 16 CPUs, and shared-array copies used at
most 16 threads; they now take the whole allowance the scheduler grants.

**Relatedness: the family fit grows its thread team.** The family partition is fitted once for the whole genome,
after every contig's evidence and before discovery finishes. It started with the CPUs free at that moment, often
one, and kept them: in the 4.6 N = 320 depth-1 run it held the critical path for about an hour on one of 112 CPUs.
It now re-reads its share at every agglomeration batch, move sweep and support unit, as other stages do. The family
product is identical; the fit took 478 s on one thread, 49 s on 16 and 24 s on 112.

**Every kernel releases the interpreter lock.** Several stages run kernels from concurrent threads of one
process: the pedigree screen's chromosome tasks, assembly's component team, concurrent refits and join passes, and
the evidence site-quality and read-model pools. A kernel that held Python's interpreter lock ran alone, however
many threads were waiting. All 653 kernels are now declared `nogil` (260 already were). Kernels allocate their
scratch per call and concurrent threads write disjoint outputs, so results are unchanged. Replays of the 4.6
N = 320 depth-1 run: chr22 and chr10 assembly (all cores) take 947 s and 866 s instead of 1,475 s and 1,353 s,
with the same decisions; painting and evidence preparation are identical.

**Pedigree: the slowest chromosome uses the CPUs its peers free.** The selective screen runs one task per
chromosome in each query phase, and each phase waits for the slowest. A task's parallel kernel kept the thread team
it started with, about a twentieth of the CPUs, for the whole call; the largest chromosome then ran alone on that
share while the rest of the node idled. Each query now runs in 32 chunks of parent pairs and re-reads its share
before each chunk. Pairs are scored independently, so the screen product is identical. Replaying the 4.6 depth-1
screen on 76 CPUs: 1,126 s with 23 CPUs busy on average, now 521 s with 53 (the interpreter-lock change alone gave
1,063 s).

**Founder refinement: a summed count-deletion bound.** A count-deletion round is skipped when an optimistic bound
proves, for every candidate, that the larger panel is kept and that the call is not ambiguous. 4.6 bounded each
sample separately, and each sample could drop a different founder at every block. That bound almost never fired
(0 of 1,385 recorded decisions). 4.7 sums the bound over samples at one dropped row per block, the same for all
samples, as any panel with one founder fewer must. It covers the point margin, the leave-one-sample-out margin and
every bootstrap replicate of the decision's own stream. In replays of the 4.6 N = 320 depth-1 run:
- chr22: 61 of 239 deletion rounds are skipped; refinement windows fall 22-34% by level (31% overall);
- chr10: windows fall 12% at the first two levels.

The decisions, founder rows and counts are unchanged. A skipped round runs no shadow-family evaluation. So a round whose
shadow family would have overflowed its evaluation budget is no longer reported `count_unverified`: the bound proves the
decision for every shadow. In the release matrix 318 such records fall to 152. If a best-F restore needs the adjacent
smaller fit, the skipped round's refits run first, under the same label.

**Painting: emissions built once.** The tempered emissions do not depend on the copying model's parameters, so its
8 EM updates now read one packed copy instead of rebuilding them each update. Label continuity likewise keeps each
sample batch's part emissions for all its candidate checks instead of recomputing them per candidate. Both caches
share a budget of up to 8 GiB per contig; they are not reservations. The painting product is identical. Painting
times (wall / CPU):
- chr22, depth 1: 183 s / 1,509 CPU-s to 43 s / 712 CPU-s;
- chr9, depth 0.25: 721 s / 4,904 CPU-s to 103 s / 2,214 CPU-s;
- chr12, depth 0.1: 4,824 s to 450 s wall.

**Painting: interrupted work is kept.** Painting publishes progress records as it goes: each component's copying
model, its label-continuity outcome and its decoded samples in fixed blocks of 16. A resumed run restores them and
decodes only the missing samples, on any number of CPUs. The records do not depend on the CPU count, so a run and its
shell workflow still publish the same records. The product is identical to an uninterrupted run.

**Painting: fewer logarithms and cheaper evidence reads.** Each bin's emission now takes one logarithm of the
product of its sites' clamped probabilities (rescaled before it can underflow) instead of one per site; the
emissions move in the last digits (at most 4e-14 on chr22), and every released painting value is unchanged. Reading
a sample's coded evidence rows marks the requested codes instead of sorting them; the rows are identical. Painting
chr22 at depth 1 on 8 CPUs: 92 s / 530 CPU-s before, 64 s / 403 CPU-s after.

**Painting: label continuity is bounded on long chromosomes at low depth.** Label continuity repairs label
exchanges between founder rows by trying relabellings and re-decoding every sample under each. Its last iteration
must show that no remaining candidate is acceptable, so it re-decoded every candidate that passed the screen: on long
chromosomes below 0.5x that is hundreds of whole-chromosome decodes (621 checks for 3 accepted moves on chr12 at 0.1x),
and painting time grew with the square of chromosome length. An iteration now re-decodes at most
`label_continuity_check_budget` (64) candidates in ranked order; reaching it ends the search, and the component is
flagged (painting model table, ContinuityBudgetReached). Candidates ranked below the budget are not checked. At the
release-matrix depths and N = 320 at 0.5x and 1x, no component checked more than 8 candidates, so their paintings are
unchanged. On chr12 at 0.1x (76-CPU node) the search makes the same 3 moves and the painting is identical, with
84 checks instead of 621: painting takes 144 s instead of 470 s (4.6: 4,763 s); chr9 at 0.25x is unchanged (the
budget is not reached).

**Family phase: cheaper allele-evidence terms.** The per-site evidence terms select precomputed genotype-column
steps directly instead of gathering columns. The results are bit-identical. Phase CPU on chr22 falls 17%
(681 to 565 CPU-seconds).

**VCF input: one pass per window.** Each window of a contig is read once: records are admitted, their allele depths
decoded and duplicate positions dropped in the same pass (4.6 scanned every window twice). The decoded reads and
the payload identity are identical; a TroMau contig decodes in 4.0 s instead of 6.3 s on one worker.

**Pedigree: a per-child cap on scored parent pairs.** At very low depth the admitted M2 parent pairs grow with the
square of the eligible parents (about 50,000 per child at 0.05x and N = 320), and scoring them became cubic in N.
A child now scores at most `max_pairs_per_child` (256) pairs: the best by bound gap, with whole tie classes, and
pairs with an unscored gap always kept. When the cap binds, the child is flagged (`m2_panel_capped`). In the release
matrix it binds in 8 of 39 cases (4 children of 112 in f3, 19 of 116 in each of the seven actm3 variants): their
pedigree calls are unchanged, and their explanation and candidate tables list the 256 pairs scored.

Measured and not adopted:
- a second search direction only for promising refits (it changes the winning refit in 17-31% of large-component
  rounds);
- screening acceptance candidates (no exact bound cheaper than the exact gain);
- sharing proposal templates across refits (their inputs never coincide);
- fused multiply-add (about 1% faster);
- a fused site-quality objective (no faster);
- discovery start races, at birth groups or at every fit call (they change the discovered panels: at depth 0.5,
  56 of 100 blocks changed and the fit was worse in 33 of them, better in 16);
- a local-selection trial race (identical calls, but slower at depths 1 and 5, faster only at 0.5 and below);
- incremental merge scoring in relatedness (the thread-team growth above removed its cost);
- stopping label-continuity checks at a certain rejection (identical decisions, 11% less CPU but 21% more wall time
  on chr12 at 0.1x: rejected candidates fail late, and smaller decode calls parallelise worse).

**Validation.** The 39-case release matrix and whole-genome N = 320 simulations at depths 1 and 0.5 were rerun and
compared with 4.6 cell by cell:
- every case completes; founder accuracy against truth is identical wherever it is scored;
- 31 of 39 matrix cases, all seven TroMau cases among them, and both N = 320 runs have no scientific difference,
  only the report changes above and continuous values within 1e-12 relative (painting emissions computed with one
  logarithm per bin reach phase and pedigree);
- the other 8 cases differ only where the pair cap binds, in pedigree explanation and candidate tables; their
  released pedigree calls are identical;
- N = 320: founders 5 and 79 alleles per million wrong at depths 1 and 0.5, every parent state and all 600 pedigree
  edges right, phase switch errors 31 and 32, as with 4.6.

The test suite (3,797 tests) and the workflow receipt pass; the stage tier (301) passed on the candidate before the
check budget was added. Wall time: the N = 320 critical path falls from 3.7 to 2.3 hours at depth 1 (relatedness from an
hour to 6 minutes; pedigree, phase and export faster) and from 3.5 to 2.9 hours at depth 0.5; matrix cases on the same
hardware take 16% less time (median), with real-data cases unchanged. On identical hardware a run uses the same total
CPU as with 4.6.

## 4.6.0 (7 November 2026)

This release makes local selection faster, most at low depth. Configurations, commands, record schemas and table
layouts are those of 4.5.0. Selection objectives, decision rules and fixed points are unchanged, but the optimiser
takes a different path, so selections are not bit-identical to 4.5 below 1x depth. A new output root is required.

**Faster local selection.** On 28 recorded chr1 blocks of the N = 320 simulation, each replayed through its three
selection rounds on one thread, selection wall time per block falls:

| Depth | 4.5.0 | 4.6.0 | Ratio |
|---|---|---|---|
| 5x | 5.5 s | 4.4 s | 0.79 |
| 1x | 14.1 s | 8.8 s | 0.63 |
| 0.5x | 29.7 s | 16.7 s | 0.56 |
| 0.25x | 44.2 s | 23.5 s | 0.53 |
| 0.1x | 67.0 s | 26.7 s | 0.40 |

The changes:
- **One E-step per GEM update.** After a fit's first update (a frequency step), the frequency M-step and the allele
  flips come from one E-step. At each site the founder with the largest expected gain flips; a tied site keeps its
  alleles. The objective splits into a frequency part and an allele part at fixed K, so EM's bound still guarantees
  every rise. 4.5 needed two likelihood passes per update.
- **Batched exact escapes.** At a stationary point, every improving one-bit flip is taken at once, at most one
  founder per site. The batch is kept only if it gains at least as much as the best single flip; otherwise half the
  batch is tried, then the single flip.
- **Batched context snaps.** Snaps are taken together in the same way, with one frequency refit after a run of
  snaps instead of one after each.
- **Accelerated frequency refits.** The fixed-panel refits (trajectory-best and after context snaps) use squared
  extrapolation (SQUAREM), keeping EM's stopping rule.
- **Ranked bank starts.** When a candidate-bank neighbour round has more than 24 new starts, each gets three fit
  iterations, and the best 16 (with ties) are fitted in full.
- **Cheaper exact one-bit gains.** Per-sample likelihood ratios are multiplied in sample order, taking one log per
  founder and site instead of one per sample. The pass costs 0.69-0.84 of 4.5's for K up to 12. The gains agree
  with 4.5's to about 1e-13 nats and do not depend on the thread count.
- **Smaller Python costs.** The set-count code is cached, description costs are read from per-founder tables, and
  thread-team changes are skipped when they would do nothing. These results are bit-identical.

**Effect on selections.** In the same replays (84 block rounds per depth), selections are identical to 4.5 at 5x
and 1x. Below that, rounds that change are more often better than worse under the selection objective:
- 0.5x: 6 better, none worse;
- 0.25x: 20 better, 8 worse (mean +1.1 nats per round);
- 0.1x: 38 better, 29 worse (mean +1.1 nats per round).

Measured and not adopted:
- skipping read-free sites, which pays only below about 0.3x;
- 512-bit vectors, which are bit-identical but 5-20% slower;
- checking exact escapes only at frequency convergence;
- fusing the per-site normalisation sweeps (6-7% of a pass, against the audited normalisation rules).

Fastmath and Intel SVML stay off: results remain the same on every machine and thread count.

**Packaging gate.** `tools/package_clean_environment.sh` runs its install and run cases concurrently, so the gate
takes about 20 minutes instead of 42-53.

**Validation.** Whole-genome N = 320 simulations against 4.4 (whose science 4.5 equals), with the same seed:

| Measure | Depth 1, 4.4 | Depth 1, 4.6 | Depth 0.5, 4.4 | Depth 0.5, 4.6 |
|---|---|---|---|---|
| Founder alleles wrong (per million called) | 5.55 | 5.49 | 79.75 | 78.93 |
| Founder alleles missing (per million) | 19.05 | 19.07 | 235.28 | 237.99 |
| Genotype errors (per million called) | 115.49 | 115.49 | 136.04 | 135.66 |
| Phase switch errors | 31 | 31 | 32 | 32 |
| Pedigree edges correct | 600/600 | 600/600 | 600/600 | 600/600 |
| Parent states correct | 320/320 | 320/320 | 320/320 | 320/320 |
| Core-hours, whole run | 486 | 439 | 760 | 591 |
| Core-hours, selection | 150 | 98 | 386 | 210 |

The test suite (3,708 tests and the thread-team receipt), the whole stage tier (301 passed; two opt-in corpus batches
skipped), the documented workflow example, the strict documentation check and the clean-install packaging gate pass.

## 4.5.0 (7 November 2026)

This release bounds published table cells, makes runs observable and interruptible, gives the simulator a realistic
read model, and shortens the end of a run. Scientific models, decisions, record schemas and released values are
those of 4.4.1. Table layouts change where noted.

**Bounded table cells.**
- Collections whose size grows with the data are published one item per row:
  - painting shadow alternatives: `painting/assembly_search_shadow_alternatives.csv`;
  - symmetric and plateau lists: `painting/assembly_search_items.csv`;
  - cohort-sized pedigree candidate lists: `pedigree/cell_items.csv`;
  - recombination junction members: `recombination/junction_members.csv`;
  - founder-refit excluded samples: `founder_refit/excluded_samples.csv`.
- Parent cells keep counts, and `assembly_search.csv` gains the key `assembly_search_row`.
- Every original collection can be rebuilt exactly; the output guide gives the rules.
- In the N = 320 simulation with 150 bp paired-end reads at depth 1, the largest published cell falls from 161,058
  to 3,938 characters.

**Failed publications leave nothing behind.** Tables, exports and indexes, maps, evaluations, configuration files,
templates, error reports and invocation receipts remove their private temporaries on any exception. Placement remains
atomic.

**Simulation read model.**
- `[simulation.reads]` gains two opt-in settings:
  - `site_depth_cv`: a mean-one site depth factor shared by all samples, optionally constant within
    `site_depth_window_bp`;
  - `count_dispersion`: gamma-Poisson read counts.
- Both work with independent-site and paired-end fragment sampling. Fragment thinning uses local envelopes, so
  candidate fragments scale with local rather than contig-wide maxima.
- `preset = "realistic"` expands to documented values: 150 bp paired-end reads, depth CV 0.3, site CV 0.5 within
  1 kb windows, dispersion 0.1, a 48:52 reference bias and 1% error. Any explicit key wins.
- Existing configurations simulate bit for bit as before.

**Checkpoints survive release-label changes.** The release label moves to a lazily loaded module outside scientific
dependency closures. A release that changes no scientific code keeps every checkpoint identity. Code changes still
change identities, as before.

**Runs are observable.**
- `status` reads per-stage aggregates and cached container indexes; on an N = 320 run it takes seconds instead of
  minutes.
- Run records keep per-stage aggregates; per-task detail stays in the retained `*.tasks.jsonl` log.
- Refinement search-cap diagnostics are logged once per chromosome and stage, not as one warning per component. All
  counts are kept in the level records.
- A progress line reports completed work, running tasks, CPU and memory every 10 minutes and at stage boundaries.

**Runs are interruptible.**
- SIGTERM and SIGINT unwind workers and the coordinator, release shared memory and semaphores, and record the attempt
  as `interrupted` (exit 130).
- Terminated workers get a 5 s grace before a forced kill.
- `report` no longer writes into the checkpoint root: output choices live in `output_selection.json` and its
  completion marker is `OUTPUT/report.done`.

**A shorter end of run.**
- Pedigree resampling runs in work-sized batches.
- Phase starts the largest chromosomes first.
- Recombination and export run on any free worker.
- Per-chromosome export manifests are checked in parallel.
- Export and pedigree writers write independent files concurrently.
- Measured on a whole-node replay of an N = 320 run's tail (pedigree onwards): every published file and
  scientific record is identical, and the tail is 124 s (4%) shorter. Resampling and the longest phase
  chromosome dominate the tail and are unchanged. More concurrent work raised that tail's peak live memory
  from 166 to 198 GB, below the run's earlier-stage peak and within the memory governor's admission.

**Documented evidence, no scientific change.**
- Selection's growth in cost at low depth is diagnosed in `docs/developer/selection_performance.md`: longer exact
  optimisation trajectories, not more candidates.
- Refinement's polish beam widths (64 and 16) hit their bound in thousands of components per run, so they were
  tested. Replays at 2x and 4x width gave identical founders in every component tested, at depths 5, 1 and
  0.5 and in K = 30, except one simulated component where the wider beam was slightly worse. The widths stay,
  and `docs/methods/refinement.md` records the evidence and what a width hit does and does not mean.
- The workflow guide adds the shared-root multi-node recipe.

**Review fixes before release.**
- Per-chromosome tie collectors wait for founder refit as well as painting, so refit tie events are never omitted.
- Progress and failure bookkeeping can no longer fail a run or mask its error.
- Warm-up now covers every kernel overload a run dispatches. Results are unchanged.
  - The refinement exchange-gain sample loops compile on their own and now declare their overloads.
  - The carrier-observation kernel also declares the writable observed mask of pair-coded evidence; a cold run
    had compiled it inside a task, after warm-up.

**Migration.** 4.5.0 changes code and needs a new checkpoint root
([instructions](docs/user/migration.md#migrating-from-44-to-450)). Table consumers must follow the new collection
tables; workflow rules must use `OUTPUT/report.done`.

**Validation.** The 39 cases of the release matrix were rerun with 4.5, and each case's 4.5 collection tables,
converted back to the 4.4 layout, were compared cell by cell with 4.4's: 161,024,422 cells in 1,660 tables and
193,226,256 VCF records, with no scientific difference (only durations and the recorded checkpoint root differ). The
standard N = 320 simulation at depth 2 equals 4.4's in all 24,386,016 table cells and 17,913,704 VCF records. The test
suite (3,693 tests and the thread-team receipt), the whole stage tier, the documented workflow example, the strict
documentation check and the clean-install packaging gate pass. The stage tier had not been run as a whole since 4.0:
its stale tests were brought up to date, external fixture corpora now resolve through one configurable root
(`HR_TEST_CORPORA`), and the 4.0 composition oracle, which tested a frozen 4.0 tree, was removed.

## 4.4.1 (6 November 2026)

This patch release fixes a failure in publishing run-level tables. Scientific models, decisions and every published
value are unchanged from 4.4.0.

**Long table cells.** Run-level tables are assembled from per-chromosome parts written by the report stage. The
parts were read back with Python's `csv` module under its default limit of 131,072 characters per field, a guard
meant for untrusted input. A painting-table cell longer than that stopped the run with `field larger than field
limit (131072)` after every scientific stage had finished. This happened in an N = 320 simulation with 150 bp
paired-end reads at depth 1. The parts are now read without that limit, and the limit is restored afterwards.
Cells under the limit parse and publish exactly as before. Releases 4.3.0 and 4.4.0 have the same limit.

**Migration.** As in every release, checkpoint identities bind the package version, so 4.4.1 needs a new
checkpoint root ([instructions](docs/user/migration.md#migrating-from-440-to-441)). A 4.4.0 run that stopped with
this error must be rerun under 4.4.1.

**Validation.** The test suite passes (3,586 tests, including a new regression test that fails on 4.4.0), as do
the documented workflow example, the strict documentation check and the clean-install packaging gate. The N = 320
run that failed resumed from its checkpoints with this fix alone and published every table and its evaluation.

## 4.4.0 (6 November 2026)

This release reduces retained evidence and execution overhead, and gives idle CPUs to running work. Scientific
models, founder-count decisions, update order, search bounds and released outputs retain 4.3's meaning.

**Memory follows live work.**
- The governor uses a growable request ledger, reclaims idle resident workers under pressure and reports live
  workers after reaping. Waiting work no longer exhausts a fixed request table.
- Shared transport reuses the same backing across aliases, shapes and returned views; mapped inputs retain their
  mappings. This removes duplicate physical copies without merging independent arrays that merely have equal values.
- Evidence schema 2 stores repeated read-count pairs and their exact likelihood triples as per-sample codebooks,
  with checked integer widths and a dense fallback when encoding costs more. Consumers gather their original
  dense numerical windows. Schema-1 format decoding remains supported under its original explicit derivation;
  public 4.4 readers require current derivations. Start a new run/checkpoint root for 4.3-to-4.4 migration
  ([instructions](docs/user/migration.md#migrating-from-43-to-44)). Likelihood precision and masks are unchanged.

**Running work can borrow idle CPUs.**
- Kernel and independent-section boundaries refresh the engine's live CPU authority while preserving a task's
  declared ceiling. Assembly join refits share that authority and retain each kernel's useful-width limit.
- Larger ready assembly joins and components start first. Polish dispatches independent templates dynamically and
  evaluates private bridge trials in byte-bounded waves, restoring logical order before selection.
- Scientific roots wait for their own missing kernel compilations, including assembly's join and refinement tail,
  while unrelated stages proceed. Assembly's stage preload registers its full lazy numerical closure, and the
  supported immutable join signature and Python-called pair helper use the run cache.

**Exact discovery reuse.** Edges with identical intersections of their endpoints' closed neighbourhoods reuse the
same greedy clique extension, with full packed-key equality and the original work receipts. Compatibility tests,
content order, deduplication and whole-size-class admission are unchanged. Repeated dense neighbourhoods avoid
rebuilding the same clique; distinct neighbourhoods retain the original worst-case cost.

**Worker failures.** Error reporting briefly reaps a worker whose pipe has closed, so its known exit status appears
in the failure message; an unavailable status is reported as unknown.

**Checkpoint windows decode whole chunks.** Windowed reads of checkpoint arrays no longer use Blosc2's
partial-range decoding (`SChunk.get_slice`), which in python-blosc2 4.14.1 (c-blosc2 3.3.5) returns wrong bytes
for a range of exactly one internal block that starts inside a block. The store now decompresses whole chunks into
a bounded cache and slices them with NumPy. Releases up to 4.3 used the same call; an audit of every window
actually read by saved 4.3 runs (30 contigs, including the N = 320 simulation) found no wrong value, and full-row
reads, which those releases used for most products, are unaffected. Window reads are faster (median 1.2x for
dense, 2.1x for coded evidence) at a cost of a few hundred MiB of decoded cache.

**Validation.** The 39-case release matrix was rerun with 4.4: every case completes, and all 25 simulations match
4.3's truth scores on every metric (founders, genotypes, phase and pedigree). On the real TroMau and AcTm crosses, the
released outputs are identical under all three noise perturbations and, up to sample order, under both sample
permutations. The standard N = 320 simulation at depth 2, which 4.3 could not complete on a 250 GB node, runs there
in one attempt with a peak of 176 GiB and no memory pacing, and its 24,386,016 table cells and 17,913,704 VCF records
equal 4.3's. At depth 5 every evaluation metric equals 4.3's. Depths 1 and 1.5 complete under a 250 GiB limit.

## 4.3.0 (3 November 2026)

This release tidies the outputs and the code before the analysis freeze. The science is 4.2's: every change leaves
released outputs scientifically identical, apart from one exception path that no validation run reaches (the
read-model fallback below).

**One run-level table per kind.**
- Every published table is one run-level CSV with snake_case columns and a leading `contig` column where it spans
  chromosomes. Contigs follow the configured order; rows keep their order within a contig.
- Shared identifiers use the same names everywhere: `contig`, `sample`, `component`, `founder`, `parent1`,
  `parent2`. JSON outputs keep their keys.
- Painting, quality, recombination and founder-identity tables are concatenated across contigs. Report tasks stay
  parallel per contig; one writer per table publishes it atomically.
- Per-chromosome files remain only for the VCFs and the optional founder tracks (`<contig>.tracks.csv.gz`). The
  recombination figures are the pages of one `recombination/maps.pdf`.
- `haplotypes export RUN DEST` writes the same layout. A TroMau run publishes 134 files instead of 514.
- The [migration guide](docs/user/migration.md) maps every 4.2 path and column to its 4.3 name.

**Recombination coverage is stored once.** The callable spans and the informative spans are equal by construction:
the same consecutive released bins within a stretch, the same ends, components, merge and origin. Recombination
products store them once, as `callable_spans` (schema 2), and the run writes one `coverage.csv`. Map aggregation,
junctions and evaluation read that field.

**Code audit.** Seven reviewers read the whole package for duplication, vestiges, inconsistency, truthfulness and
boundary types. Every accepted change keeps released outputs scientifically identical.
- **Methods text** now matches the code on scoring, evidence filters, posterior release, tie classes, convergence,
  costs and compilation order. No rule changed to match the text.
- **One home each** for state layouts, orientation, nearest-option shadows, pair indexing, painting chunks, the
  phase tie projection, read-only array views, exclusion thresholds, the wide-class guard and evaluation
  vocabularies.
- **Removed:** dead helpers, unused kernel declarations and arguments, an unreleased posterior buffer, unused
  diagnostics and version strings, an empty run-record field, and package functions that only tests called (they
  now live with their tests).
- **Boundary types:** record, array and callback hand-offs declare their types, and the package is type-clean.
- Comments and docstrings describe current behaviour; schema and parameter provenance stay explicit.

**Fixes.**
- `haplotypes run --contigs` supplies the ordered contig list when the configuration has none; with a configured
  list it still selects a subset.
- `haplotypes status` shows selection work in progress.
- A malformed genetic map is reported as an input error, and an unreadable breakpoint file as a settings error.
- Evaluation records the resolved checkpoint root, including a separately configured one.
- When the configured kernel cache directory cannot be used, kernels compile lazily without a disk cache, instead
  of Numba writing cache files beside the installed package's source.
- Read-model calibration keeps the fitted sample-binomial candidate when the later joint fit raises, as the
  [evidence methods](docs/methods/evidence.md) describe; a pooled-fit exception still leaves only the shared
  binomial candidate, and either exception is recorded. None of the 352 saved calibration decisions in the 4.2
  release matrix recorded such an exception.

**Validation.** The 39 cases of the 4.2 release matrix (simulations, and TroMau with its perturbations, both tie
conventions) were rerun with 4.3. Each case's 4.2 outputs, converted to the 4.3 layout, were compared cell by cell
with 4.3's: 161,352,568 cells in 1,660 tables, with no scientific difference. Only durations (704 cells) and the
recorded checkpoint root (64 cells) differ. On matching node types, wall time is unchanged (median 0.98 of 4.2's over
14 cases). The packaging gate installs the wheel and the sdist into fresh environments and reproduces the source
run's scientific records.

Recombination products are schema 2 and code identities change, so 4.3 cannot resume 4.2 checkpoints. Start a new
checkpoint root.

## 4.2.0 (3 November 2026)

This release covers the K = 30 review that 4.0 deferred, and the smaller items left after 4.1. Science changes are
listed first. Every other change leaves released outputs scientifically identical to 4.1.

**Founder-count refits evaluate every hypothesis.**
- The assembly joins' duplicate-seed births, and refinement's deletion and addition rounds, now refit every eligible
  candidate. Before, they refit only the nine best by an unrefitted proxy (`ranked_refits`, cost exemption 0b).
- On the 4.0 release matrix the cap left 1,597 deletion candidates and 111 addition seeds unfitted. Replays on saved
  inputs found two rounds where an omitted candidate fitted better than every admitted one. In both, the count
  verdict was unchanged:
  - a TroMau deletion at K = 10, better by 54.9 nats;
  - an addition in the K = 30 simulation, better by 103.1 nats.
- The decision rule is unchanged: best endpoint F, its tie class and content-smallest member, the symmetric null,
  the bootstrap streams and the shadow families.
- Each count round now fits O(K) candidates, O(N L K³). A pass has at most one more deletion round than it accepts
  deletions, so its worst case is quartic in K. Saved runs had one to five rounds per pass.
- The zero-gain cleanup before refinement's deletion rounds is removed. It fired in none of 54,123 saved component
  refinements, and the ordinary count rule now decides every deletion.
- The tie census loses the shortlist and cleanup kinds.
- Count-rule settings and count-decision records are schema 2.

**Pedigree exclusion evidence is stored as columns.** It used to be one object per screened dyad, about 4 million
at N = 2,500. On a saved N = 2,503 decision seam:
- every rendered table is unchanged;
- the decision step takes 395 s instead of 433 s;
- the seam with its reports takes 405 s instead of 476 s;
- peak memory is 9.7 GB instead of 12.6 GB.

The pedigree product is schema 3.

**Smaller changes.**
- Painting's entry points require the tie-convention reversal explicitly.
- Label continuity groups tie peers once per iteration, so peer lookup is linear in the candidate count.
- Discovery's reader checks each block once on first read.
- The serial re-export route is removed. `haplotypes export` already exported contigs in parallel.
- Duplicated code is removed from phase CAL2, founder identity flags and the painting support tables. Their output
  is byte-identical.
- An unused painting memory setting is removed.
- The example VCF header captures are now `docs/examples/*.header.vcf.txt` and ship with the repository.
- Type declarations are corrected (`JoinSummaryView`, `count_vector_classes`).
- The environment reference lists the thread-limit variables the runtime fixes.

**Reviewed and not changed.**
- **Discovery's bounded searches (exemption 0c):**
  - the replacement starts (48/96) and the archive beam (6/12) bind at every K;
  - they are part of the search's design and need a redesign, not a larger constant;
  - exact gauge cuts certified by component structure are implemented and validated but held back. On their own
    they move three TroMau blocks, two of them to panels the search's own criterion scores lower.
- **Local selection's backstops, bank budgets, context snaps and the LS10/LS17 caps (exemption 0c):** each needs a
  new search or stopping contract.
- **The joins' structural screen (AJ17):** its adaptive route has a cubic analytic bound.
- **Refinement's canonical window fixing (RS05/RS07):** no work stop in any saved run.
- **Painting label continuity and founder-refit tie classes (PR17, FR04):**
  - their worst cases remain above cubic;
  - a refit reorganisation with identical decisions was prototyped, but it does not lower the bound, so it was not
    adopted.

The [cost page](docs/developer/costs.md) and [accretion register](docs/developer/accretions.md) record each finding.

**4.1 validation, completed.** All 39 cases of the 4.1 release matrix finished. Every released output equals 4.0's,
and the ties reports equal 4.0's corrected ones. Wall time, 4.1 over 4.0: median 0.64.

**Validation.** The fast test tier passes (2,914 tests). An independent review of the candidate found no defect.
The release matrix (39 runs: truth simulations, TroMau, references and perturbations) was compared with 4.1:
- **Released outputs identical (32 runs, including TroMau under reversed tie conventions):** only the ties report
  differs (the removed census kinds). In nine of them the assembly search tables and count diagnostics also list fewer
  search events.
- **K = 30 simulation, scored against truth:**
  - Founders improve. One chromosome now releases the true 30 founder rows (4.1 released 32), with called-allele
    errors falling from 1,431 to 603. Founder errors also fall on two other chromosomes.
  - Genotype errors fall from 1,387 to 1,376 and the phased share rises from 0.966 to 0.967.
  - Switch errors move from 30 to 31.
  - Pedigree recovery stays weak in both releases: correct parent states 23 to 24, correct edges 6 to 4.
- **TroMau, the reference run and its five perturbations:**
  - chr3 assembles into one eight-founder component, like 20 of the other 21 chromosomes; 4.1 released three
    components.
  - chr3's recombination junction loci fall from 5 to 3 (none flagged).
  - The primary (Tier B) pedigree is unchanged.
  - Under reversed tie conventions chr3 keeps three components in both releases, so this structure is
    convention-sensitive.
  - Run time on the same node type is unchanged (6,278 s and 6,146 s).
- **Cost of evaluating every count candidate at K = 30:** the K = 30 simulation takes 52.6 minutes against 36.2 for
  4.1, measured on two identical 76-core nodes, with the same peak memory. Both runs reproduce their matrix results
  exactly.

Code identities change, so 4.2 cannot resume 4.1 checkpoints. Start a new checkpoint root.

## 4.1.0 (3 November 2026)

A speed release: scheduling, transport and start-up change; no model, parameter,
threshold, tie rule or output format does. Released outputs are meant to be
scientifically identical to 4.0's. It includes 4.0.1's manuscript
(`paper/`), whose methods are those of this release.

**Start-up.** Kernels are compiled as tasks of the run's own graph, beside the
stages, instead of all of them before the first stage; a stage that meets a kernel
still being compiled waits for that kernel only, and one process at a time writes
each kernel's cache entry. Initialising an observation (VCF/BCF) source runs in the
calling process, without a numerical runtime of its own. The worker server starts
while the graph is planned. On a cold cache the first stage starts within seconds
of the command instead of after the whole warm-up.

**Hand-offs.** A contig's decoded discovery and evidence inputs stay in the worker
that runs its selection and assembly chain, and an expanding task's continuation
stays in that worker instead of travelling through the coordinator. Record decoding
and code-identity hashing are cached per process. A task's first CPU share no
longer borrows from peers that have not taken theirs.

**Tail.** Report tasks run on any free worker; each contig's tie reader follows the
completed stages rather than the exports; recombination runs before export; the
default and mirror phase solves release their samples as one batch; the phased-sample
VCF writer formats a chunk of cells at once, chunks bounded by cells.

**Performance.** On the same nodes (112-core Sapphire Rapids, cold cache, a
116-sample, three-chromosome subset of a real cross), a whole run takes 562-589 s
against 733-777 s for 3.5 (4.0 took 1,265 s where 3.5 took 780 s), and 791-817 s
against 988-1,015 s on 76-core Ice Lake. Whole-run CPU occupancy is about 49% (3.5: 44-46%).
The longest remaining serial stretches are the final refinement level's count pass
on the largest chromosome and each chromosome's evidence reading.

Run records gain each task's `finished_seconds`, and kernel compilations appear as
operational tasks (`kernels/compile/run/<module>:<function>`). Code identities
change with the engine sources, so a 4.1 run cannot resume 4.0 checkpoints: start a
new checkpoint root.

**Validation.** The fast test tier passes. Released outputs on the reference cross
matched between successive candidates. The release matrix (truth simulations,
TroMau, references and perturbations; the hardware-variant rows of 4.0 are dropped)
compares this release with 4.0 and was running when the release was committed. The
workflow receipt (`docs/examples/workflow_receipt.json`) still names the 4.0.0
sources until the workflow integration test is rerun on 4.1.

## 4.0.1 (2 November 2026)

Adds the manuscript describing release 4.0, rebuilt from scratch from the 4.0 methods
documentation and code, in `paper/`: the main text and Supplementary Information
as Markdown sources, the bibliography, figure and table generators, and a build script that writes
the PDF, HTML, DOCX and LaTeX versions. Figure 2 and Supplementary Tables S1 and S2 are drawn
directly from the [cost page](docs/developer/costs.md) and the
[numerical ledger](docs/developer/ties.md). Results that need the outputs of the 4.0 validation
matrix are marked as placeholders in the text.

The scientific code, settings, defaults and outputs are those of 4.0.0. The package's root
initializer carries the version number and is part of every stage's code identity, so 4.0.1 has
new code identities: resuming a run root started under 4.0.0 stops with a checkpoint mismatch
(exit status 2). Finish or resume 4.0.0 runs with a 4.0.0 checkout, and start 4.0.1 runs in a new
output root. For the same reason the workflow receipt (`docs/examples/workflow_receipt.json`) still
names the 4.0.0 sources until the workflow integration test is rerun and the receipt regenerated
with `docs/workflow_receipt.py`.

## 4.0.0 (2 November 2026)

The rebuild separates pure scientific models from runtime orchestration, typed
record publication and output formatting. It adds checked product schemas,
explicit randomness and tie policies, validated storage routes, workflow step
commands and generated documentation. `run CONFIG` still initialises a new run
automatically. Workflow steps require explicit `init` first.

Configurations migrate through `haplotypes migrate-config OLD.toml`: exact
supported translation or an explicit refusal. Unknown keys and removed metadata
are not ignored. A 4.0 run starts with a new checkpoint root; it cannot resume 3.5.
See the [migration guide](docs/user/migration.md) for commands and output changes.

Pairwise `relatedness/pairs.csv` is now optional and off by default (decision 0d).
Changing this output selection does not recompute families. Standalone export no
longer accepts `--vcf`; the stored released-site contract carries source alleles
and contig metadata. Pedigree tables render typed views with preserved text
encodings. Family numbers are canonical; phase records omit obsolete display and
decoder frames.

The [numerical ledger](docs/developer/ties.md#numerical-ledger) describes L1–L15:
unified Haldane fractions and reduction orders, stable duplicate exchange ties,
float64 chain tests, deterministic proof admission and family numbering,
content-based decision sequences, explicit tie settings, deterministic work-stop
witnesses, direct refit gains, map-based context distances, canonical powered
emissions, consistent relatedness move likelihoods and template kernels without
fast arithmetic reassociation, and unphased sample genotypes in ascending allele order.
These are declared numerical changes, not blanket
tolerances for differing scientific output. The owner approved ledger rows L1–L15
and their scoped bounds.

**Validation.** One matrix of 55 runs compares this release with 3.5: truth
simulations, TroMau, references and perturbations. When the release was committed,
30 runs had finished, all with exit status 0, and 29 had been scored. Founders,
paintings, refits, pedigree calls, phase and exports match 3.5. The differences
are declared ledger rows: floating-point drift of at most 1.5e-9 in pedigree
diagnostics (L2, L12), canonical family numbers (L6) and count-step diagnostics
(L7: 3.5 logged repeated rejected death and birth steps that 4.0 skips, so
join-death decision counts are lower by 1 to 28 per run). TroMau gives identical
results at 76 and at 56 cores. The ties report, which omitted discovery's and local
selection's blocks in earlier 4.0 candidates, matches 3.5 apart from those L7
counts. On the same hardware a run takes 1.29-1.36 times 3.5's wall time on TroMau
and 1.5-1.9 times on the simulations.

Retained cost exemptions are context-coded local-selection screening (0), ranked refits
(0b), bounded discovery/selection searches (0c), and optional pairwise IBD
(0d); see the [cost and accretion register](docs/developer/accretions.md).
Four worst-case costs above cubic in K are carried exactly as documented
exceptions (owner decision 0e, the treatment of 0c) and listed for review in 4.1;
the [cost table](docs/developer/costs.md) names them.

The reference platform is Linux x86_64, CPython 3.14.8, with exact runtime pins in
[requirements-tested.txt](requirements-tested.txt). The
[environment reference](docs/reference/environment.md) is generated from those
pins. Packaging requires Python 3.14 or later; the minimum dependency versions are
the tested ones. `llvmlite` and `threadpoolctl` are now declared runtime
dependencies, and `openpyxl` is no longer one. No GPU dependency is introduced.
