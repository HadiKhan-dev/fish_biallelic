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
## pr02 Painting bins: reference windows, fine Morgan bins, centres, bp edges

First partition selected sites into `W` mirror-symmetric reference windows (`build_reference_windows`):

1. **Equal-Morgan split:** partition selected sites symmetrically into equal-Morgan intervals of width at most `reference_window_morgans` (`0.002` M = `0.20` cM), omitting empty intervals.
2. **Physical and site caps:** split dense windows exceeding `reference_window_max_bp` (`200_000` bp = `200` kb) symmetrically by physical span (when site count reaches at least `max(2, 2 * reference_window_min_sites)` or exceeds `reference_window_max_sites`), then apply a palindromic site-cap split at `reference_window_max_sites` (`1024` sites).
3. **Mirror-symmetric coalescing:** merge windows below `reference_window_min_sites` (`25` sites) or `reference_window_min_bp` (`25_000` bp = `25` kb) in symmetric local-best rounds while keeping combined genetic span at most `reference_window_merge_max_morgans` (`0.02` M = `2.0` cM), site count at most `reference_window_max_sites`, and (for bp-only merges) physical span at most `reference_window_max_bp`.

When `reference_grid` is `True` (used for `painting/refit_reference` and calibration), each reference window is emitted directly as one bin (`B = W`, `window_index = 0..W-1`). Otherwise (`reference_grid = False`), each reference window is subdivided symmetrically into fine bins satisfying $\Delta M \le$ `max_bin_morgans` (`0.00025` M = `0.025` cM, holding within-bin diploid switch probability $2 r \ell = 0.001 =$ `RELEASE_ERROR` at `COPYING_RATE = 2/M`) and site count $\le$ `max_bin_sites` (`64` sites, palindromic split), omitting empty intervals. Inside each parent reference window holding multiple fine bins, a mirror-symmetric sparse fine-bin coalescing pass (`_symmetric_coalesce_spans`) merges adjacent fine bins whenever either holds fewer than `min(min_bin_sites, max_bin_sites)` sites (`min_bin_sites = 5`) while keeping combined site count at most `max_bin_sites` and combined genetic span at most `fine_bin_merge_max_morgans` (`0.005` M = `0.50` cM, with no physical bp bounds); this prevents 1-SNP bin proliferation on sparse arrays while remaining an exact no-op on dense WGS and never crossing reference-window boundaries. Every fine bin lies strictly inside one reference window and stores its parent index in `PaintingBins.window_index: int64[B]` (non-decreasing contiguous `0..W-1`), so consecutive fine-bin groups nest exactly inside the reference decode. Compute centres (exact integer site-position sums divided by bin site count) and half-open bp edges from the declared coordinates. Binning is deterministic, chromosome-mirror symmetric, and independent of task windows or sample batches.

Implementation: [science/painting/states.py](../../haplotype_reconstruction/science/painting/states.py), [contracts/painting.py](../../haplotype_reconstruction/contracts/painting.py).

Parameters by name: `max_bin_morgans`, `max_bin_sites`, `min_bin_sites`, `fine_bin_merge_max_morgans`, `reference_window_morgans`, `reference_window_max_bp`, `reference_window_min_bp`, `reference_window_max_sites`, `reference_window_min_sites`, `reference_window_merge_max_morgans`, `reference_grid`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(L_s). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr03"></a>
## pr03 Local allele-equivalence keys and multi-member states

Partition trajectory classes by local allele equivalence within each bin and assign the smallest class index as the equivalence key. Preserve multi-member states for release. Local equality does not establish chromosome-wide row identity.

Implementation: [science/painting/states.py](../../haplotype_reconstruction/science/painting/states.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(C L_s); O(B S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr04"></a>
## pr04 Tempered binned emissions (robust site emission, informative sites and eligibility, design effect, windowed construction, packing)

The independent-marker score forms the starting point for both grids. When reads can span markers,
the [conditional read calculation](#conditional-read-history) adjusts this score and its divisor.

For each sample/pair/bin, sum robust centred site logs in site order and divide by `1 + max(n_w - 1, 0) r`, where `n_w` is that sample’s informative-site count over the bin's whole parent reference window identified by `PaintingBins.window_index`. Whole-reference storage windows and sample tiles preserve the values, including label-continuity parts of bins. Informative-site counts accumulate in int64. NumPy’s internal int64 input conversion belongs to the sample/window workspace and is bounded by that window. The run-calibrated or fixed divisor `d` converts to Kish's site correlation `r = (d - 1) / (NOMINAL_WINDOW_SITES - 1)` using `NOMINAL_WINDOW_SITES = 100`.

Implementation: [science/painting/emissions.py](../../haplotype_reconstruction/science/painting/emissions.py), [science/painting/hmm.py](../../haplotype_reconstruction/science/painting/hmm.py), [stages/painting/tasks.py](../../haplotype_reconstruction/stages/painting/tasks.py).

Parameters by name: `NOMINAL_WINDOW_SITES`, `observation_fit_folds`, `emission_log_floor`, `divisor_grid`, `calibration_folds`, `INFORMATIVE_SPREAD`, `WINDOW_BYTES`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L_s S(S + 1)/2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr05"></a>
## pr05 Label-level copying process (painting/transitions.py)

Each track copies one of S labels (the C founder classes and BACKGROUND, the unexplained copy). Across an edge of d Morgans a track resets with probability ρ = 1 − exp(−r d) (r the component's reset rate per Morgan, estimated in [pr08](#pr08) from `initial_switch_rate`) and then copies a label drawn from the destination law π: π(BACKGROUND) = w, the unexplained copy's mass ([the unexplained copy](observation.md#ux01): initialised per contig from discovery's block estimate `UnexplainedCopyEstimate` and refined per component at painting's bin scale by MAP-EM in [pr08](#pr08)), and π(class) = (1 − w) / C. Per track, P(L → L) = 1 − ρ(1 − π_L) and P(L → M) = ρ π_M (M ≠ L); π is the process's stationary law and the first bin's label prior. With w = 1/S it is the uniform chain over the S labels (change probability ρ(S − 1)/S). BACKGROUND emits from the cohort ALT frequency, the unexplained copy's law at the copy level: one vector per site, the mean over samples of the evidence's leave-one-out cohort ALT frequency, from which a sample's two BACKGROUND tracks draw independently. The painting does not use the two-copy cohort genotype law of a wholly unexplained sample; the cell redraw of the final paintings keeps its own cohort (the held-out reference prediction). Fitting, decoding, label continuity and the family phase read the same record (reset probability per edge, destination law); every contraction is a rank-one update per track, O(S) per track state. The pedigree does not read this record: its preparation takes the released classes of the [reference decode](pedigree.md#reference-projection), which is itself decoded under this process, and prices a change between adjacent bins with one meiosis's Haldane recombination fraction on the working map. A zero-length interval keeps every label.

Implementation: [science/painting/transitions.py](../../haplotype_reconstruction/science/painting/transitions.py).

Parameters by name: `MINIMUM_SWITCH_PROBABILITY`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr06"></a>
## pr06 Class x fidelity copying chain (track states, transitions, initial law, structured emissions)

Augment each copying label with its permitted faithful/panel-error states. Label changes follow the copying process ([pr05](#pr05)); a label that stays keeps or changes its fidelity by the panel-error chain, a label that moves draws its fidelity from that chain's stationary law. The panel-error chain is a two-state process in base pairs: a run starts at rate share × λ and ends at rate (1 − share) × λ per bp, so across an edge of d_e bp (between bin centres) a_e = share z_e and b_e = (1 − share) z_e with z_e = 1 − exp(−λ d_e) (at least `MINIMUM_SWITCH_PROBABILITY`): the error share is stationary on every edge whatever its length, and runs have mean length 1 / ((1 − share) λ) bp. Combine two ordered tracks into the diploid state; the initial law is the stationary law (destination law × stationary fidelity). Error states describe panel mismatch, not extra inferred founders.

Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py).

Parameters by name: `SHARE_BOUNDS`, `ERROR_RATE_BOUNDS`, `MINIMUM_SWITCH_PROBABILITY`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n B S'^2); O(K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr07"></a>
## pr07 Exact scaled forward-backward of the chain (expected statistics, label-pair posterior masses)

Run scaled forward/backward recurrences in fixed within-sample order, computing expected transition statistics and label-pair posterior masses. Scale every step consistently. Samples may run independently, but reductions across samples use the declared estimator order.

Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(n B S'^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr08"></a>
## pr08 Copying-model estimator: fixed MAP-EM updates of (r, share, λ, w), M-step searches, named log-grid rounding; estimation batches

Start from the named copying/error parameters and execute `estimation_iterations` (8) fixed MAP-EM updates. The reset rate starts at `initial_switch_rate`; the panel-error chain starts from the run's shared tract process ([the unexplained copy](observation.md#ux01): share `TRACT_SHARE`, mean run `TRACT_LENGTH_BP`); and BACKGROUND's destination mass w starts from discovery's contig estimate (`UnexplainedCopyEstimate`, clipped to `MASS_BOUNDS = (1e-6, 0.95)`). Each E-step supplies, per edge, the expected label changes $m_e$ and expected tracks staying on BACKGROUND $s_{B,e}$ (BACKGROUND's stay probability differs from a class's under a non-uniform destination law) for the reset rate's M-step (`rate_update`: a scan of `RESET_RATE_SCAN_POINTS` (61) points on a logarithmic grid, then a bounded Brent search in log r inside the best bracket; the update never lowers the objective), the expected error-run starts, ends, faithful and error stays per edge with stationary draws for the `(share, λ)` M-step (`fidelity_update`, L-BFGS-B with analytic gradient in `(log share, log λ)` from the previous values, moment start, and `FIDELITY_RATE_STARTS` log-spaced rates across `ERROR_RATE_BOUNDS`), and the per-sample, per-bin expected BACKGROUND track count $b_{n,b}$ accumulated directly inside the backward loop ($O(NB)$ memory, zero $S \times S \times B$ allocation) and reduced across eligible samples in canonical ascending sample order (`ordered_sum`) for the destination-mass M-step (`mass_update`, 4.44 `D-proc(a)` `em_mle_jeff`). Using the mirror-symmetric total expected BACKGROUND stationary draws $b_0 + \sum_{e=0}^{B-2}(b_{e+1} - s_{B,e}) = \sum_{b=0}^{B-1} b_b - \sum_{e=0}^{B-2} s_{B,e}$ and class stationary draws $c_0 + m_C = 2 N_{\mathrm{elig}} + \sum_e m_e - (b_0 + m_B)$, `mass_update` maximises the strictly concave expected complete-data MAP objective under a $\mathrm{Beta}(1 + \alpha, 1 + \alpha) = \mathrm{Beta}(\tfrac{3}{2}, \tfrac{3}{2})$ log-prior (half-draw Jeffreys/Krichevsky-Trofimov pseudocount `MASS_PRIOR_ALPHA = 0.5`, whose MAP mode matches the $\mathrm{Beta}(\tfrac{1}{2}, \tfrac{1}{2})$ posterior mean $(x + \tfrac{1}{2}) / (n + 1)$):
$$Q_J(w \mid r) = (\mathrm{bg\_draws} + \alpha)\ln w + (\mathrm{class\_draws} + \alpha)\ln(1 - w) + \sum_{e=0}^{B-2}\left[s_{B,e}\ln(1 - \rho_e(1 - w)) + s_{C,e}\ln\!\left(1 - \rho_e\left(1 - \frac{1 - w}{C}\right)\right)\right]$$
over `MASS_BOUNDS` by a safeguarded Newton iteration on the strictly concave objective (at most `MASS_NEWTON_STEPS` (40) steps, with a geometric bisection step whenever a Newton step would leave the bracket), keeping the previous $w$ unless improved; the effective sample size is the recombination segment count $2N(1 + r L_M)$ (invariant to bin resolution $B$ and $O(1)$ in $K$), cleanly separating recombination-scale missing founders from bp-scale panel-error tracts. A component without an anchored class has no error state; its fidelity chain is reported at the share floor. Final estimates `(r, share, λ, w)` are rounded to `estimate_grid` (`2^-6`) in natural-log space. Sample reductions follow sample order independently of memory batches. Run-level calibration, described below, supplies the outlier mixture and divisor before each component's final fit.

No coordinate M-step lowers its part of the expected complete-data MAP objective, and the tempered emissions do not depend on `(r, share, λ, w)`, so the exact MAP objective $\mathcal{L}(r, s, \lambda, w) + \alpha \ln w + \alpha \ln(1 - w)$ never falls in exact arithmetic. A fall of more than `EM_DECREASE_RELATIVE` times its magnitude plus `EM_DECREASE_NATS`, or a non-finite value, means a numerically corrupted E-step: the fit raises an invariant error instead of returning a model. Rounding moved the recorded fits of the 4.23 runs by at most 5.6e-16 relative; the corrupted TroMau label-strength fits of the first QC A repair fell by 1.2e-4 to 3.9e-4 relative and collapsed to a boundary point. The 4.44 `N-paint` audit across 14 `(contig, mode)` cases verified that `estimation_iterations = 8` hits the convergence knee (`4` under-converges; `16–32` spends 2–4x compute on `< 0.008%` boundary-tail LL with no consistent truth gain) and `estimate_grid = 2^-6` matches unrounded switches and published errors on 14/14 cases (`<= 0.01%` label diffs) while snapping float32/batch/swap drift (`<= 7.2e-8` unrounded post-4.43) to bit-identical parameters.


Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py), [science/painting/read_chain.py](../../haplotype_reconstruction/science/painting/read_chain.py), [science/painting/read_decode.py](../../haplotype_reconstruction/science/painting/read_decode.py), [stages/painting/tasks.py](../../haplotype_reconstruction/stages/painting/tasks.py), [science/painting/run.py](../../haplotype_reconstruction/science/painting/run.py).

Parameters by name: `initial_switch_rate`, `estimation_iterations`, `estimate_grid`, `RATE_BOUNDS`, `SHARE_BOUNDS`, `ERROR_RATE_BOUNDS`, `MASS_BOUNDS`, `MASS_PRIOR_ALPHA`, `FIDELITY_RATE_STARTS`, `EM_DECREASE_RELATIVE`, `EM_DECREASE_NATS`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L_s S^2/2); O(N B S'^2); O(B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr09"></a>
## pr09 Chain Viterbi with the stated tie rule under both traceback conventions

Decode both conventions with the structured two-track Viterbi recurrence. Apply the same-label/fidelity and label-change candidate rules before centring scores. Ties use the declared Viterbi policy and traceback convention; the decoder does not replace them with a generic argmax.

Both traceback conventions use the same conditional likelihood increments. The [read-history
filter](#conditional-read-history) runs once in marker order. The estimated model is approximate,
and Viterbi is exact for its frozen scores under the stated tie convention. Reversing a traceback
does not reverse the read-history filter. The estimator can consequently respond to the direction
of the input chromosome.

Cost and scope: O(N B S'^2) for the structured copying search, in addition to the pilot.
The recorded traceback buffers and checkpointing schedule bound the live work per batch.

Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py).
Parameters by name: `VITERBI_TIE`. See the [parameter reference](../reference/parameters.md) for the tie band.

<a id="pr10"></a>
## pr10 Parsimonious track order of decoded paths and painted switch counts

Walk decoded track pairs left to right and choose the parsimonious ordering by homologue changes, then visible changes under the fixed tie rule. Accumulate the gauge swap and count biological label switches. Pure track swaps are gauge and must not inflate switch counts.

Implementation: [science/painting/hmm.py](../../haplotype_reconstruction/science/painting/hmm.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(n B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr11"></a>
## pr11 Switch intervals, combined candidate masks of both conventions, canonical track order

Combine candidate masks from both traceback conventions, identify switch intervals, and assign a canonical track order from unordered masks. At observed sites a missing named allele uses the panel frequency and BACKGROUND uses the cohort frequency when supplied. Treat these laws as distinct when they differ by more than the informative precision floor. A pair sharing a missing named allele is also distinct from independent draws. The smaller mask supplies the declared gauge representative. Interval ambiguity is preserved, not converted to a confident single-row track.

Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py).

Parameters by name: `MAXIMUM_MASK_STATES`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n L_s); O(n B); O(n B S^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr12"></a>
## pr12 Release posteriors qF and qAF (min over the two conventions' Viterbi pairs)

Compute the faithful Viterbi-pair posterior qF and its local allele-equivalence posterior qAF, and take the conservative value over the two conventions. These values feed staged release; they do not independently create a new acceptance threshold.

The same pass summarises the release chain's pair posterior for the product (4.34): per sample and bin the `PAIR_MASS_TOP` largest posterior masses of unordered state pairs with both tracks copying faithfully (an ordered pair and its swap summed, the masses qF reads), in decreasing pre-storage (float64) mass, equal masses then by pair ID (`ComponentPainting.pair_states`, `pair_masses`; the stored masses are float32, so unequal ranked masses can appear equal in the payload); `1 - sum` is the rest of the posterior (other pairs and every panel-error state). Ineligible samples carry sentinel paths (-1) and computed pair masses that neither the family-phase ties (fp11) nor the refit's carrier weights (refit fr08) read. Four pairs held at least 0.99 of the mass in at least 99.7 % of eligible bins on the 4.33 replays (96.1 % on ti10); a dense posterior would be about 18 GB on a TroMau-sized run at K = 30, four pairs about 150 MB. The founder refit reads them ([fr08](refit.md#fr08)).

Implementation: [science/painting/fidelity.py](../../haplotype_reconstruction/science/painting/fidelity.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(n B S'^2); O(n B S^2 S); the pair summary O(n B S^2 PAIR_MASS_TOP). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr13"></a>
## pr13 Release rule: staged gate, statuses, member sets, direct support, released switch counts

Apply the faithful unordered-pair gate first, then the locally allele-equivalent direct-support gate. Assign local, interval, low-posterior and ineligible statuses in the declared precedence. Use inclusive continuous posterior thresholds without a tie band. An interval cannot release a bin that failed the staged rule.

The rule runs at two levels (4.36). The published calls (`ComponentPainting.published_status`, `published_member_ids`; read through `published_view` and `Painting.published`) apply it at the shared release posterior 1 - `RELEASE_ERROR` ([release](release.md#rel01)): the painting tables, the pair sharing ([pr20](#pr20)) and the founder release's carrier rule read them. The evidence release (`labels`, `classes`, `status`, `member_ids`) applies it at `minimum_release_posterior` (0.9): the family phase's tie boundaries read it, and pedigree preparation reads it from the reference decode as released whole-trajectory classes together with the support of the selected markers. The contamination screen ([Contamination](#contamination)), the founder refit ([fr08](refit.md#fr08)) and the family phase's site errors and local-phase withholding ([fp13](phase.md#fp13), [fp20](phase.md#fp20)) read the label-pair posterior stored beside it (`pair_states`, `pair_masses`), and absorb label errors in their own models. The pedigree reads no posterior: the reference decode stores neither the label-pair posterior nor a label-error summary, and the compact record it leaves ([the reference decode](pedigree.md#reference-projection)) holds classes, selected alleles, marker counts and window centres only. Every published call is an evidence call with the same decoded state (a setting check keeps the evidence level at most the published one), so a published stage-1 track keeps its evidence label and class, and a track below the budget whose local allele-equivalence posterior reaches it is published as its local key. The published member sets are appended to the evidence member sets, whose ids are unchanged. On 30 simulated 4.35 runs, label pairs between 0.9 and 0.99 were 4.75 % wrong and those between 0.99 and 0.999 2.14 %; above 0.999 0.11 %. Reading the budget in every stage lost true parent edges (adq: 33 to 28, all through one clean parent that the contamination screen flagged only at the budget; sr003: 122 to 120, through the founder refit) and fragmented phase sets (+8 to +45 % on five designs; not with the refit alone at the budget), so the later stages keep the evidence level until they read label posteriors.

Implementation: [science/painting/release.py](../../haplotype_reconstruction/science/painting/release.py), [stages/painting/tasks.py](../../haplotype_reconstruction/stages/painting/tasks.py), [science/painting/run.py](../../haplotype_reconstruction/science/painting/run.py).

Parameters by name: `minimum_release_posterior`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N B); O(N B + B C). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr14"></a>
## pr14 Decoder execution: memory-granted sample batches and the packed-emission cache

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

The stage sizes independent sample batches to the active thread grant and memory headroom.
It retains untempered pilot scores, observed masks and design quantities within the component budget.
Within one component the cache indexes scores by founder panel, marker and bin geometry, outlier
rate and original sample number. A wider, narrower or shifted request reuses all matching rows
in sample order and scores only contiguous gaps. Each retained run owns its arrays. When the
remaining budget fits a prefix, it copies only that prefix. With no room, the calculation simply
continues without storing new rows. A changed panel or marker grid needs new histories. An
accepted label exchange clears the trial scores before refitting. When the label order is fixed
and every score fits, the stage can release the much larger per-site read arrays after each
batch. Partial coverage or a possible exchange still allows their reuse within the lease.

Both copying fits reuse the same untempered scores with separate divisors. When the packed
upper triangle fits, EM can read it throughout the fit.
Label verification uses the same budget at a different time. Phase reads its own observations.
A projected score contains read history and is never stored as a reusable marker likelihood.

At each component the stage checkpoints the initial fit, label outcome, optional refit after an exchange,
confidence fit and fixed sample blocks of the decode. A restored model can use a new batch size, including
during label checks. The compact pedigree calculation omits dosage and ranked-pair arrays even in its
temporary decode records. Both grids preserve sample order during reduction.

Implementation: [stages/painting/tasks.py](../../haplotype_reconstruction/stages/painting/tasks.py), [stages/painting/compute.py](../../haplotype_reconstruction/stages/painting/compute.py), [science/painting/run.py](../../haplotype_reconstruction/science/painting/run.py).

Parameters by name: `EMISSION_CACHE_MAX_BYTES`, `PILOT_CACHE_BYTES`, `AMPLITUDE_CACHE_BYTES`.
Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

For one panel, indexing the cache costs O(N) per complete pass, with O(N (S² B + L_s))
storage before the memory limit. See [conditional read history](#conditional-read-history) for
the cost of computing missing rows.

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

Admit candidates meeting the named switch-gain gate, rank gain tie classes, and move equivalent repairs to their leftmost placement. The score screen uses scalar part emissions. Test actual painted switch gains and the loser/winner criterion before acceptance. For a read-state fit, rebuild the candidate's conditional read scores over the whole component and decode both traceback conventions at the original copying fit. Read-state trial checks are lazy. If no trial needs checking, there is no measured before/after switch count. Refit the copying model after accepting the final repaired panel. Group the ranked tie peers once per iteration without changing their order or ambiguity rule. Ranked candidates and tie peers share `label_continuity_check_budget` charged checks per iteration. Capability-changing peers are rejected without a decode or charge, even when that budget is spent; cached verdicts also need no charge. An acceptable peer makes its class ambiguous. If a distinct, unchecked, capability-preserving peer remains when the budget is spent, withhold the undecidable repair, end the search, flag `check_budget_reached` (ContinuityBudgetReached in the painting model table), and record `painting.relabel_class_budget`. This conservative outcome can withhold a correct repair whose class needs more checks than the budget. Recompute scores and candidate checks after each accepted repair until none qualifies or `label_continuity_max_moves` (default 256) repairs have been accepted. At the move cap, one screen pass checks whether any candidate still reaches the label-level screen threshold (`label_continuity_minimum_switch_gain` units); if so, the search records `painting.relabel_move_budget` without setting `check_budget_reached` (this is the screen-level check rather than full-model acceptance, so remaining screened candidates can still fail capability or loser-ratio checks) and stops. The 4.44 `N-paint` audit across 17 saved runs, TroMau, and synthetic truth stress tests confirmed zero budget hits (`max_checks = 11 << 64`), 3/3 planted exchanges recovered in 3 checks at `K = 30`, zero false positives on 15–65% shared recombinant lineages, retention of the TroMau `chr7` repair (`gain = 2.26`), and 1/20 crossover tolerance at `label_continuity_maximum_loser_ratio = 0.1`.

Implementation: [science/painting/label_continuity.py](../../haplotype_reconstruction/science/painting/label_continuity.py), [core/ties.py](../../haplotype_reconstruction/core/ties.py).

Parameters by name: `label_continuity_minimum_switch_gain`, `label_continuity_maximum_loser_ratio`, `label_continuity_check_budget`, `label_continuity_max_moves`, `WIDE_CLASS_QUANTA`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: With J links, Q <= J K(K-1)/2 candidates per iteration. Tie-peer lookup is O(Q) after ranking. For a check budget b, charged checks are at most b, including peers. Decoded look-ahead results count as checks only when consumed; reserving their allowance bounds waiting trials at b - 1. Physical trial decodes are therefore at most 2b - 1 for b >= 1 and zero for b = 0. This excludes the baseline decode, winner-direction diagnostics and final verification. Each trial costs O(N (B + J) K^2), so trial work per iteration is O(b N (B + J) K^2), in addition to the cubic gain screen and ranking. Accepted repairs strictly decrease the integer switch total and are capped at `label_continuity_max_moves` (default 256).

<a id="pr18"></a>
## pr18 Label continuity verification, row maps, outcome record, winner directions

Verify the accepted row maps preserve class/capability structure and strictly improve the required painted-switch total. Record winner directions and identity status; winner switch directions (`direction_flank_bins`) inspect flanks bracketing each link point of at least 2 bins on each side, expanded to cover at least `label_continuity_direction_morgans` (`0.0005` M = `0.05` cM) and capped by `reference_window_max_bp` (`200` kb) so $\Delta M = 0$ coldspots stay local. A repair whose verification fails cannot be accepted solely because its screen looked favourable.

Implementation: [science/painting/label_continuity.py](../../haplotype_reconstruction/science/painting/label_continuity.py), [contracts/panels.py](../../haplotype_reconstruction/contracts/panels.py).

Parameters by name: `label_continuity_direction_morgans`, `reference_window_max_bp`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N B S'^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pr19"></a>
## pr19 Painting stage order, product, records and views

The stage orchestrates model fitting, label continuity, decoding and release, in that order. It owns checkpoint progress and cache budgets; science computes models and batch results. Publish typed painting and model diagnostics with declared source identities under `painting`. Founder refit, family phase, recombination, exports and evaluation read this fine painting. After the founder refit, the `repaint` stage decodes the refitted panels on the reference-window grid (`reference_grid = True`, `B = W`) under `painting/refit_reference`, bound to the fine painting’s derivation, the refit’s derivation and the run’s contamination decision; pedigree preparation reads its compact reference-grid evidence, with the original per-window units. See [pedigree input](pedigree.md#reference-projection). Besides the released tracks, each fine component keeps its decoded pair path (`ComponentPainting.paths`: each track's Viterbi state in the run's convention and canonical track order, -1 for ineligible samples; family phase reads it inside guarded abstention gaps, [fp11](phase.md#fp11)) and the release chain's top faithful pair masses ([pr12](#pr12)); full posteriors are not stored. It also keeps the published calls beside the evidence release ([pr13](#pr13)). Product schema 6 (`PAINTING_SCHEMA = 6`, carrying `PaintingBins.window_index`).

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

Once all analysed contigs have final assemblies, each contig fits `observation_fit_folds` (`3`) read-independent
calibration folds on the reference-window grid (`reference_grid = True`). Each component's selected sites are
partitioned into mirror-symmetric contiguous physical fold blocks (`build_calibration_fold_blocks`): target physical
width `min(calibration_fold_max_bp, max(calibration_fold_min_bp, 2 * read_sharing_reach_bp))` (`10` kb–`100` kb),
clamped to `[>= calibration_fold_min_sites, <= calibration_fold_max_morgans]` (`>= 15` sites, `<= 1.0` cM) with
`<= calibration_fold_max_morgans` (`1.0` cM) strictly taking precedence over `>= calibration_fold_min_sites` on sparse
arrays (and tiny single-block components split symmetrically into `min(folds, n_sites)` parts). Fold `f` hides blocks
with `k % observation_fit_folds == f` (`k % 3 == f`). The reference fits use the same confidence divisor as the
painting, the pilot outlier rate, zero allele-misread rate and the exact evidence leave-one-out law. The confidence
divisor is set by the read-state configuration or selected on the scalar route before the reference folds run. The
predictions from the three folds cover every selected marker.
Each prediction averages the genotype laws of the founder label pairs over their held-out
posterior masses, including the background label for error tracks. A pair's genotype law is the one its site emission
uses: the two homologues of one class share one allele, also where the class is uncalled.

At each observed cell, the joint fit uses the site's prediction for that sample in the retained
branch and the mean prediction of the other samples in the redraw branch. It maximises the
likelihood over one outlier rate per sample and one shared misread rate. Both starts first run
projected Newton with the analytic arrowhead Hessian. The fitter accepts the Newton result when it
meets the rate-score tolerance below, every observed sample has positive curvature, and the shared
rate is at a strict bound or passes the Schur complement check. Other starts use a scaled-logit
L-BFGS-B search followed by Newton polishing. With the misread rate fixed at the joint estimate, a
one-dimensional likelihood fit estimates the common outlier rate used by painting. The held-out
reference models are fitted once at the pilot rates.

The calibration verifies both starts against the projected gradient in rate space. At an active
bound the score may point out of the legal range. The maximum remaining absolute score per
observed cell must be at most 10⁻⁷. The fitter compares the starts with a direct sum of cellwise
log likelihood ratios. It flags a split as unresolved when the shared rate or a sample rate differs
by at least 0.0001 between starts within 10⁻⁶ NLL (or 32 floating-point spacings of the pooled NLL
if larger). A singular shared-rate direction or a best fit that fails the rate-score check also leaves
the split unresolved. A sample with no rate information is individually unresolved. The solution
with the better NLL supplies the working downstream rates, including a common outlier rate
re-estimated at its shared misread rate. If no cells are observed the working rates are the pilot
outlier rate and zero misread. `painting/calibration.json` also records the diagnostic flag
`sample_rate_at_top` for libraries whose conditional likelihood range reaches `exclusion_epsilon_flag`
(`0.03`; diagnostic-only flag; no downstream scientific stage reads it). Each range contains the rates in [0, 0.5] with `2 × ΔNLL ≤ 2.70554` from the fit at fixed misread and
other sample rates. This nominal likelihood criterion uses the independent-cell model.

For interior rates the 95% sandwich intervals cluster by physical genomic block within each contig,
summing all libraries' influences within each block of `SANDWICH_WINDOWS_BP` (`50` kb and `500` kb,
using each observed cell's physical bp coordinate aligned per contig) before squaring.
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

On the legacy scalar route (`read_classes = 1`, skipped on the default read-state route), each contig evaluates every `divisor_grid` value and
`calibration_folds` fold at the pilot outlier rate, zero allele-misread rate and the exact
evidence leave-one-out law. Fold f hides the f-th of `calibration_folds` contiguous near-equal
parts of every reference window: those selected sites are unobserved for every sample during
fitting and label continuity, and every window keeps the rest of its own sites. (In the 4.44 `N-paint` audit across 7 scenarios, octave `divisor_grid` `1..256` bracketed every selected optimum while finer half-octave grids overfit the held-out proxy, `calibration_folds = 3` matched or outperformed 5 folds at `0.60x` cost, and `observation_fit_folds = 3` avoided 2-fold downward `ε` bias while agreeing with 5 folds within `|Δε| <= 7.3e-5`.) The evidence
divisor corrects for dependence among the sites within a window, so it is tested where that
dependence acts: by predicting part of a window from the rest of it (hiding whole windows
scores a window predicted from its neighbours only, and prefers no tempering at all). Component preparation, continuity,
and decoding-grid construction otherwise follow painting. Forward-backward then
returns every ordered emission-label pair's posterior mass, mapping each error track
independently to BACKGROUND. All originally observed hidden sample-site cells contribute
log sum_ij m_ij [(1 - eps) sum_g G(g | p_i, p_j) (K_d L)_g + eps B], where L is normalized,
p is the called allele or background frequency, and G is the pair's genotype law under the site emission (two
different labels or BACKGROUND draw independent alleles; the two homologues of one class share one allele, so
G = (1 - p, 0, p) for i = j below BACKGROUND). This is the confidence objective: the held-out log posterior predictive density.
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
of the decoded labels. Confidence emissions equal the path emissions multiplied by the ratio
of their path and confidence divisors. This applies to both grids. The reference decode fits its own
parameters after correction, with label order fixed from the fine panel. Its release is consumed by
pedigree preparation. Family phase receives the fine painting’s confidence correlation and constructs
its own evidence. The optional diagnostic `ComponentPainting.label_error` is disabled in both grids.

With the read state (`read_classes` > 1) both strengths are fixed (`stages/painting/calibration_tasks.py`) and
no divisor fits run: every analysed contig publishes an empty divisor record. The path divisor is
`path_divisor` (4). The confidence divisor is `confidence_divisor` (8). It tempers the release posteriors,
including the reference-grid evidence for pedigree, and the family phase emissions. Until 4.24 it was chosen per run, from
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
allele-evidence chains then consume that library's corrected loss, the covering depth per homologue that
loss implies (mean called depth / 2 / (1 - loss)), and a memoryless carry refitted to the library's
sharing curve at the corrected loss: the survival of a read over a gap of d bp is exp(-d / carry). The
fitted length masses do not enter the chains; they give the loss and are kept as a diagnostic of the fit.
The per-library calibration report records the decision, contrasts, support and uncertainty.
The working estimate assumes local continuity of the underlying coverage intensity and a contiguous common
footprint at very short gaps. Independent-site observations and whole-cell dropout can violate those assumptions.

The run uses the read state when `read_classes` > 1. Which libraries share reads, and how far, is decided from the
data (`stages/painting/read_state.py`).
Every analysed contig's read-sharing estimate (evidence stage) is tested, and the samples are grouped
into sequencing libraries by divisive splits tested the same way. All these tests share one
family-wise level: a library shares reads when some lag bin's excess exceeds z* standard errors,
z* = Φ⁻¹(1 − α / M), with α = `sharing_detection_alpha` (1 %) and M every one-sided test the
procedure can make, fixed before any test is read: each contig's lag bins that hold site pairs, once
for the all-sample estimate and four times for each of at most 2^`library_levels` − 1 candidate
splits (the parts' difference in both directions and each part's own estimate). Counting only the
all-sample bins accepts a split of std's chr18 on noise. The count does not correct for the split
being chosen from the same depths: two-means partitions of one library give contrasts above z*, and
the material survival difference (`library_survival_tolerance`) is what rejects them. A library
without sharing is the zero-survival case of the same read chain, not another model: nothing is
carried between its sites, and it has the same foreign class as every
other library, by the same computation. No route and no shortcut depends on
whether any library shares reads: a run in which none does takes the same calibration and fixed
strengths as any other run with `read_classes` > 1. The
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
The mixed replay released 92 of 98 true parent edges and had zero false parent edges, including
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

Every library with measured read sharing uses one survival law between sites, the memoryless carry
$\phi(d)=\exp(-d/\lambda)$. The carry $\lambda$ in base pairs minimizes the inverse-variance weighted residuals of
the bin-averaged exponential against the library's read-sharing curve, keeping the zero-lag loss of the
length-mixture fit. The read chain is first-order, and the memoryless law is the only one whose survival composes
over the evidence grid and any selected-site subset to the same value: the sharing it implies over a distance does
not depend on how many sites lie in between. No threshold on the site spacing chooses a form. The law is an
approximation of the measured curve for every library: on paired-end libraries (carry about 125 bp) it reproduces
the survival at the usual site gap to within about a fifth and gives half the measured sharing at 300 bp; on
30 kb libraries it is within 0.02 to 0.10 of the measured sharing from 300 bp to 30 kb. A library without measured
sharing has survival zero at every gap.

### Foreign-read class

A small share of a library's reads can come from another sample (barcode cross-talk, carry-over between runs). The
read chain carries such a read as one further class beside the own read classes. The class is one state whatever the
number of founders.

`[painting] foreign_read_share` declares the share: the fraction of a sample's reads assumed foreign, in `[0, 1)`,
default 0.001. It is not estimated. Zero, or any value below 0.0001, removes the class. The model is intended for
shares up to 0.0025
(see the limitations below).

**Model.** The foreign class $f$ represents Poisson occupancy (at least one foreign read at the site).
For a newly arriving foreign read, assign probability `FOREIGN_BACKGROUND_PRIOR` to BACKGROUND, whose
alleles follow the cohort frequency, and split the rest equally over named labels. A surviving read
retains its donor identity in the fixed-pair calculation below. Survival follows the library's read survival $\phi$, and
new foreign reads arrive as $\mathrm{Poisson}(m(1-\phi))$, where the Poisson mean foreign depth is
$m=2\,\mathrm{share}\,\mathrm{covering}$ (covering per homologue). Writing $p_0=\exp(-m)$, $p_1=1-p_0$,
$q=\exp[-m(1-\phi)]$ (the probability that no foreign read arrives), $p_{01}=1-q$, and the reversible exit probability
$r=p_0\,p_{01}/p_1$ (with limit $1-\phi$ at $m=0$), with $T$ the own classes' operator over the gap and $\pi$ the own
class law at the site, the chain over the own classes and $f$ is

| From | To own class $j$ | To $f$ |
|---|---|---|
| own class $i$ | $q\,T_{ij}$ | $p_{01}$ |
| $f$ | $r\,\pi_j$ | $1-r$ |

The class law gives $f$ the probability $p_1=1-\exp(-m)$ and the own classes $p_0\,\pi$. This is the exact reversible
Markov transition for Poisson occupancy: $(p_0\,\pi,\,p_1)$ is stationary and satisfies detailed balance with the chain
at every survival $\phi$ and foreign depth $m$.

The genotype likelihood anchors the class's site factor. The factor is the count ratio of replacing one of the
sample's own bases by an independent donor base, averaged over which read is replaced and over the library's loss
probability. With $p$ the conditional donor ALT frequency the homozygous replacement ratio is $p\,r_{\mathrm{ALT}}+(1-p)\,r_{\mathrm{REF}}$, the ratios of an
ALT and a REF donor base. The observation misread probability acts on every molecule before base error, and the
same raw cohort redraw likelihood enters the numerator and the denominator. A mirror pair swaps the own homologue
classes and leaves the foreign class in place. Unobserved sites have unit factors.

At a site with a [conversion or misfit mixture](refit.md#fr09), each
component of the mixture has its own replacement ratio. For a homozygote
with ALT probability $p_j$ and an opposite donor with ALT probability $q_j$
under the same conversion channel, replacing one of $n$ reads, $a$ of them
ALT, has ratio
$$
R_j = (a/n) q_j/p_j + (1-a/n)(1-q_j)/(1-p_j).
$$
Average these ratios with the component probabilities conditional on the
observed counts and the recipient genotype. The cohort redraw has ratio one.
This is equivalent to taking a ratio of two mixtures. Multiplying an already
converted genotype likelihood by a replacement factor based on ordinary
sequencing error can give an incorrect homozygote more support than the
allele actually read. If the only read is replaced and read loss is zero,
both recipient homozygotes give the same likelihood for a fixed donor.
The two sparse ratios are interpolated for donor misreading and conditional
read loss before the missed-allele calculation.

Heterozygous configurations use a one-read shift of the minor-class split, averaging the donor allele
and the own-read split under separate conditional distributions. A missed allele takes the surviving
homozygote branch. This factorization approximates their joint posterior.

Libraries with full QC A correction ([Contamination](#contamination)) carry no foreign depth: $m=0$ for them in the
repaint and in every later consumer of the corrected likelihoods (pedigree preparation and family phase). Their corrected likelihood is already a fitted foreign-read model, with its own
$\alpha$ (0.010 to 0.24 on TroMau) and a population or donor law, so the class would explain the contaminant's reads
a second time. With no entry and no arrival their foreign class is unreachable, and its factor is zero at the row's
observed sites. A GL-anchored or unit factor there let the unreachable class dominate the max-normalised backward
messages on long reads and underflowed the own classes. The correction is site by site, so it does not model a long
contaminant read that spans many sites. Partial correction reduces the
foreign depth in proportion to the remaining uncorrected weight.

<a id="conditional-read-history"></a>
### Conditional read history

Both the initial painting and the corrected reference-grid painting use the same
[filter](../../haplotype_reconstruction/science/painting/pilot.py). Within a bin, it retains the
conditional distributions of homologue read classes and donor identity for every unordered
founder pair. The conditional distribution of own classes given foreign occupancy is also
tracked. The joint distribution of donor and own class is approximated by their product given
foreign occupancy. Missing stretches advance these distributions through the composed transitions.

Within a small tile of sites, all recipient pairs with the same ordered allele probabilities
share the site coefficients. Deterministic REF and ALT calls, unresolved named alleles and
the background law receive distinct codes. Two copies of a single unresolved named founder
share one allele draw. Different named founders draw independently even when their
probabilities match. The filter retains separate read, donor and copying histories for every
pair. If the unresolved named alleles have different probabilities, it evaluates each pair
directly.

At a bin boundary, form the preliminary copying transition T = (1 − ρ)I + ρ1πᵀ from the initial
switch rate, map distance and discovery estimate of background mass. Weight each current pair
by its path-strength likelihood. For the pair masses and each joint read feature X, propagate
Tᵀ X T and normalize by the appropriate transported mass. This uses the two sets of marginal
sums and the grand total. Off-diagonal pairs contribute both orientations, with reflected
homologue classes and unchanged donor identity. There is no truncation by founder count.

The resulting conditional log likelihood increments adjust the ordinary genotype scores.
Hold these increments fixed through all eight updates at each strength. The pilot omits
the fitted fidelity state and conditioning on future data. This can alter confidence around
recipient switches or long stretches of correlated observations. Exact copying inference on
the frozen scores does not remove that approximation. A proposed founder exchange changes
the pilot history and receives a fresh whole-component check.

For L markers, K founder classes, C own-read classes and B bins, per-sample work is
O(L K²(C² + K) + B K²(C + K)) plus O(B K²) per copying update. Private read history uses
O(K²(C + K)) space. The memory lease also covers the site tables, scalar emissions and masks.
The [grouped copying fit](../../haplotype_reconstruction/science/painting/fidelity_blocks.py)
combines transitions sharing a destination probability on fully anchored panels. The general
fit handles other panels, checkpointed histories and unsupported numerical ranges.
A retained batch of scaled emissions can serve successive updates of one strength.
The fit expands a packed score triangle only on a cache miss or when the general
calculation needs the ordered scores. Neither strength inherits scaled values from the other.
The [depth table cache](../../haplotype_reconstruction/science/shared/depth_tables.py) computes
class transitions for the retained depth supports, using the positive split sum when a
complement would be numerically unstable.

Calibration records per-sample mean and minimum depth and the fitted error and balance law.
These depend on raw counts. Both painting grids and phase can reuse them after allele refit or
contamination correction. The whole-contig minimum is diagnostic. The bypass test still uses
the actual component span. With zero fitted loss, the unseen depth offset is exactly zero, so
the resident table supplies the transition between observed depths directly. This simplification
preserves the chance that the same read covers both markers.

When fitted loss requires an adaptive range of unseen reads, the first pass can save
the width selected at each raw site. This optional cache uses one byte per sample and
site, with a 32 MiB limit per contig. A matching fine-painting identity fixes the raw
counts, library assignments, fitted losses and calibration. Reuse also requires both
endpoints of the depth process to match and every requested row to be present.
Changing which interior sites are selected affects how transitions are composed after
depth fitting. Repaint and phase recalculate the restricted depth posterior, transition flows, site
likelihoods and their own read histories. A changed span, missing batch, streamed
table or absent cache triggers a fresh support calculation.

The repaint after the founder refit reads the calibration's held-out cohort redraw law, as it does at zero share. The corrected reference decode reads the likelihoods through the
[allele-loss channel](observation.md#ob02) at the run's site rates ([refit fr09](refit.md#fr09)): its scalar emissions,
read-state site factors and release posteriors; the fine painting and the calibration keep $m=0$ (the
rate is not identifiable before founders exist).
4.26 re-fitted that law on the refitted panels when a positive share met changed founder alleles, to keep it
consistent with its donor label law; with that law gone the re-fit is gone too.

**Historical comparison (before coherent donor compression).** Known-truth long-read design (30 kb reads, 5× depth, 60 samples, 8 contigs, 41.5 to 41.9
million called genotypes, 98 true parent edges), at the default share of 0.001. "Per founder" is 4.26's model with
one foreign state per founder label; its share was estimated, except in the first row, where 0.001 was declared.

| True foreign share | Genotype errors: class off | 4.27 | Per founder | Correct parent edges: off | 4.27 | Per founder | CPU-hours: off | 4.27 | Per founder |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 10,560 | 10,722 | 11,338 | 96 | 96 | 96 | 8.2 | 8.7 | 19.4 |
| 0.03 % | 14,974 | 11,575 | 11,558 | 98 | 98 | 98 | 8.1 | 8.6 | 20.4 |
| 0.1 % | 27,754 | 14,718 | 11,404 | 88 | 96 | 98 | 8.3 | 8.7 | 19.2 |
| 0.25 % | 53,907 | 19,954 | 12,774 | 86 | 96 | 98 | 10.0 | 8.9 | 21.3 |

No run released a wrong edge. A declared share of 0.0025 gave 10,801, 11,584, 14,042 and 19,392 errors and the same
edges. Short reads do not need the class: on a paired-end design with 0.3 % foreign reads the errors were 26,405
without it and 26,393 with it, with the same 124 parent edges.

**Limitations.**
- A persistent foreign read spanning a recipient switch can bias switch and genotype support, with possible
  downstream effects on parentage and phase. In a two-bin stress case, condition on a REF homozygote
  followed by either homozygote, with switch probability 0.1. Give each bin one REF and one ALT read,
  base error 0.01, survival one, foreign depth 0.002, opposite homozygous founder labels and BACKGROUND
  frequency 0.5. Enumerating the persistent donor gives switch probability 0.0365 after averaging over
  foreign occupancy. The compressed prefix gives 0.1000. This limiting example isolates the approximation
  and does not measure its frequency. With zero survival this source of dependence vanishes.
- On clean data the class changed genotype errors by -1.0 % to +4.1 % against a run without it across six designs,
  with identical pedigrees.
- The share is declared. A share far below the truth leaves foreign reads to the own classes. Above about 0.25 %
  of long reads the model is not adequate: prevent such contamination when the libraries are made (pooling after
  ligation, unique dual indexes).

### Read-state tempering

In both painting grids and family phase, library carry distance c in bp gives a weight
w = exp(−500 / c), with w = 0 when carry is absent. The same formula applies across read lengths.
For eligible heterozygote observations the likelihood multiplier is (1 − w) + wγ, where γ is
the ratio of the symmetric binomial probability to the fitted read-model count probability.
At fixed depth this mixes two normalized laws. At finite carry the adjustment is partial.
Corrected, overridden, bypassed and missing
cells receive no heterozygote adjustment.

For n informative markers in a parent window and site correlation r, define the ordinary divisor
D = 1 + max(n − 1, 0)r. Let R be the mean, over informative markers i, of the sum over informative
markers j of exp(−distance(i,j)/c), with unit limit at zero carry. Two ordered scans compute R.
Set E = 1 + max(n/R − 1, 0)r. The [pilot builder](../../haplotype_reconstruction/science/painting/projected.py)
uses D + w(min(D, max(E, √(1 + 99r))) − D). This interpolates the residual design effect and
retains the shared floor. The reference distance is a model choice. The fitted read survival at
each physical gap still governs the molecule transitions.

The following historical measurements used the earlier read-matrix tempering calculation.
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
and set-aligned errors, and removed 31 % of the genotype errors of the realistic long-read design; released pedigree edges were
identical in all of them. The bc8, hsrand and std results stayed close to the D5 baseline. All released pedigree
edges matched truth. Famhs 2.5x went from 94 to 93 of 98 true edges. The release withheld G0_B → F1_2 when its
bootstrap fraction fell from 0.709 to 0.671, crossing the 0.70 cutoff. The true pair remained the local winner and
leave-one-block-out passed with 14 of 15 replicates. The prototype that corrected only the visible matrices also
withheld the edge at confidence divisor 1, establishing the correction as the trigger.

Single-value grids skip their corresponding calibration fits. Setting `divisor_grid=(10.9,)` with `reference_grid=True` gives `r = (10.9 - 1) / (NOMINAL_WINDOW_SITES - 1) = 0.1` for both strengths.
Every fine painting and repaint depends on the final run calibration identity and
uses the same estimates. After the founder refit, the `repaint` stage decodes the
refit's founders on the reference-window grid (`reference_grid = True`) with the same
parameters, calibration, evidence and map, fitting its own reference-resolution copying
chain and passing the fine painting's label-continuity outcome without row maps (the
refit's panels already carry them): `painting/refit_reference`. Pedigree consumes that
reference-grid evidence. The compact record retains the released class assignments, marker
evidence and map geometry needed by pedigree preparation. Compute selected-marker support
while the corrected observations are resident. Refit and correction can change support even
inside a stable fine path, so a fine-bin center label cannot substitute for this calculation.
Founder refit, phase, recombination, export and evaluation consume the fine painting.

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

**Painted genotype law** (4.36). The painted genotype is read from the label pair posterior, not from the released
classes: at each site, law(g) is the mass of the painting's top faithful pairs (`pair_states` / `pair_masses`) whose
two states are classes called at the site with ALT dosage g. Pairs naming BACKGROUND or a class uncalled at the site,
and the remainder 1 - sum(top masses) (other pairs and every panel-error state), name no genotype. A sample without informative observations in that component has zero named mass even when its stored posterior includes named pairs. The site enters with
weight W = sum_g law(g) <= 1 (it abstains in proportion to the unnamed mass, never renormalised into a call). The
pair masses are stored in float32, so the law is resolved only to that precision: an entry that leaves W unchanged
(W + entry rounds to W) names nothing (on known-truth runs nearly every site carried such entries, near 1e-10). A site's
population-law likelihood is the marginal over its painted genotype, W log sum_g (law(g) / W) Bin(k; d, p_g); a
plug-in (each site's reads split over its law's cells) would read a heterozygote's reads in a homozygous cell as
foreign and inflate alpha wherever the law is split. The 4.35 screen read the 0.9 evidence release (a site painted
only where both released classes were called), which flagged a clean founder library on a known-truth run with 1 %
foreign reads in every library, and three more at the release budget (0.999).

**Estimation.** Sufficient statistics per contig: each library's read sums over (painted genotype, binned q) cells
from the sites whose law sits on one dosage (each weighted by W), the other sites one by one (q bin, reads, law), and
every ordered pair's expected sums over (painted genotype, donor painted genotype) cells (each site weighted by the
product of the two laws); the run sums them over the analysed contigs. Construct each contig's read sums, genotype
laws and fitted heterozygote means in input coding before pooling. Alpha and e are both continuous (4.50), alpha on
`CONTAMINATION_ALPHA_BOUNDS` and e on `CONTAMINATION_ERROR_BOUNDS`, in the mixture fit, in its alpha = 0 reference, in
the donor ranking and in the donor fit. In the coordinates (u, alpha), u = (1 - alpha) e, every cell's ALT probability
is affine (u + alpha q, h + alpha (q - h), 1 - u - alpha (1 - q)), so the cells' log likelihood is concave on a convex
set. A bracketed Newton solve profiles alpha over the best e at each step. The slope is the partial derivative
at the inner optimum. The interior curvature is the Schur complement. At alpha = 0 the cells' own error is
the homozygous cells' minor-read fraction clipped to the error bounds. If the data identify only the combined
mismatch probability, the fit takes the smallest alpha attaining the maximum. Before 4.50 e was profiled on fourteen fixed values up to 2 %
while alpha was continuous, so a clean library whose error lay between two values or above the top was fitted with a
positive alpha: at 1.45 % own error, 0.96 % foreign reads, enough to be corrected among clean controls. The population
law maximises the marginal likelihood by EM over the split sites' genotypes (E-step: each site's reads split by its
genotype posterior at the current fit; M-step: the cells solve on the cells plus those expected reads), from the
one-dosage cells' own fit, until a step raises the marginal likelihood by no more than `CONTAMINATION_EM_TOLERANCE`
(relative). A split site's binomial terms depend on it only through its (q bin, ALT reads, depth) cell, so each
evaluation computes them once per distinct cell. With split sites the alpha = 0 reference maximises the marginal
likelihood over e directly (a log-spaced scan of `CONTAMINATION_ERROR_SCAN_POINTS` values, then a bounded scalar
search between the best value's neighbours); the zero-alpha reference with a free ALT fraction per genotype, below, is
fitted by the same EM.

**Flag.** A library is corrected when alpha exceeds the cohort's median alpha (its clean level) by at least
`CONTAMINATION_ALPHA_FLOOR` (0.008), its likelihood-ratio statistic reaches `CONTAMINATION_Z_FLOOR ** 2` (16), and the
robust z of alpha over the cohort >= `CONTAMINATION_Z_FLOOR` (4). Both are
needed: clean libraries carry a misfit floor (alpha 0.004-0.009 on known truth, highest in a systematic subgroup, the
F1s of TroMau-like crosses), so a robust z alone flags clean libraries and a fixed floor alone ignores a noisier
cohort. The floor is on the excess over the median because the clean level moves with the data: under the realistic
simulator's artefacts a clean half-sib cohort sat at alpha 0.010-0.017, where a fixed 0.01 floor let its founders
(0.020) be flagged. The excess of 0.008 matches a fixed floor of 0.01 at the clean level of the validated cohorts
(median alpha 0.0014-0.0018); on their saved reports and TroMau's it changes no other decision. On five known-truth runs the rule flagged none of about
560 clean libraries and 14 of 15 contaminated ones (the miss: a realized share near 1 %, which changed no call).

When the cohort MAD is zero (for example when the median fitted share is zero), the robust z is reported as zero. In
that case no cohort spread exists to compare with, and the library's own likelihood decides: it qualifies when its
excess over the cohort median reaches `CONTAMINATION_ALPHA_FLOOR` (0.8 %), its likelihood-ratio statistic reaches
`CONTAMINATION_Z_FLOOR ** 2` (16), and its support over a zero-alpha reference with a constant ALT fraction fitted
separately to each painted genotype also reaches `CONTAMINATION_Z_FLOOR ** 2` (16). That reference absorbs constant
read bias within a genotype and requires evidence linked to the other libraries' ALT frequency q. The threshold is a
working cutoff.

**Donor.** For a corrected library the best sequenced donor is the largest donor-law likelihood-ratio statistic on
the pair's shared painted sites (log likelihoods over different site sets are not comparable). It is named only when
its donor-law excess over the cohort median alpha reaches `CONTAMINATION_ALPHA_FLOOR`, its donor-law likelihood-ratio
statistic reaches `CONTAMINATION_Z_FLOOR ** 2`, and its same-homozygote residual, (minor-read fraction where library
and donor are the same homozygote minus the clean libraries' fraction) / alpha_D, is at most
`CONTAMINATION_DONOR_RESIDUAL` (0.04): a true donor adds no foreign reads there (0.001-0.016 on known truth), a relative
standing in for an unsequenced source does (0.079-0.213). A stand-in's donor law lost pedigree edges, so without a
named donor the population law corrects (partially).

**Correction.** The corrected library's likelihood rows are rebuilt from its counts under the model above (binomial own
reads: the read model's heterozygote overdispersion is not carried for corrected libraries); unflagged libraries keep
their rows exactly. Compute and return the corrected likelihoods in input coding.

An assigned donor supplies its ALT-read probability averaged over its painted genotype law. For the unnamed mass
1 - W (BACKGROUND, an uncalled class, the remainder, or a site outside the painting), average the donor's
genotype-specific ALT-read probabilities under its genotype posterior. The posterior combines the Hardy–Weinberg prior at the leave-one-out allele frequency with
$(1-\epsilon)(K_d L_D)(g) + \epsilon(q \cdot L_D)$, using the checked painting's $d$ and $\epsilon$ and the evidence's
stored cohort genotype frequencies $q$ in the same coding. At $d=0$ the cohort redraw still contributes to this
fallback. The recipient's corrected GLs remain raw for downstream observation scoring.

When any library of the run is flagged, consumers read a copy-on-write `CorrectedLikelihoods`
view over each contig's likelihoods that replaces only flagged sample rows and leaves unflagged
libraries backed by the original evidence (the flags are run-wide); otherwise their evidence
path is unchanged.

**Tiers** (`quality/contamination.csv`): clean; corrected; interpret_with_care when the correction's alpha exceeds
`CONTAMINATION_CARE_ALPHA` (0.05).

**Known limits.**
- A source outside the cohort can escape detection. When its alleles do not follow the other libraries' ALT
  frequencies, the fit can interpret foreign reads as the library’s own error. In a simulation with a 5 % mixture
  and 0.46 % own error the fitted mixture was at most 0.4 % and the fitted error reached 2.85 %. A corrected library
  without a named donor whose own error is `CONTAMINATION_ABSORBED_ERROR` (2 %) or more is marked
  interpret_with_care (`alpha_lower_bound` in the table).
- The painting's per-library outlier rates come from the run calibration, before the correction (a known-truth check
  with the uncorrected rates still recovered every lost edge).
- Only genotype likelihoods are corrected: the read-state class likelihoods (painting, repaint and family phase's
  read matrices) still read the raw counts. Validated with the read
  state on for short reads, not for long reads. The corrected libraries carry no uniform foreign-read class
  ([Foreign-read class](#foreign-read-class)): its donor ratios assume uncorrected likelihoods.
- The empirical null assumes most libraries are clean: with 45 % of a synthetic cohort contaminated 23 of 135 were
  missed, with 60 % all were.
- The known-truth checks ran at about 10x; a clean control at 1-5x (older simulator) flagged no library.
- The donor law reads expected cells (each site weighted by the product of the two painted genotype laws), a plug-in
  rather than the population law's marginal: exact where both laws sit on one dosage, biased towards a larger share in
  proportion to the split mass. On the 4.36 checks few sites stay split once unresolved entries are dropped; a design whose
  painting is uncertain over long stretches may overstate the donor share of a corrected library.
- The genotype law conditions on the painting's posterior, which has seen the library's own reads in the bin: a small
  double use of the reads, stated rather than corrected.
