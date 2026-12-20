# Family phase

Family phase conditions on frozen painting, refit alleles and released parent edges. Two convention solves optimise a founder-mosaic objective; release requires their agreement while preserving uncertainty and phase-set boundaries. N is samples, B bins, L sites, S labels and E parent edges. The modular conditional model does not refit upstream ancestry or pedigree. A converged coordinate ascent need not be a global optimum.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="fp01"></a>
## fp01 Component model inputs: bins, reference-window index, labels and tempered pair emissions (cache or recompute)

Use the fine painting's label order, bin geometry, reference-window indices and calibrated
confidence correlation. Recompute the symmetric pair scores from the current observation law,
including corrected libraries, site overrides and allele loss. The cohort prediction excludes
the scored sample. Painting's original scores cannot be reused because both the observations
and the cohort prediction can change. Both convention solves share the resulting phase scores.
The heterozygote read correction decreases with the fractional weight of conversion
or misfit. Even at high depth, phase still evaluates an active heterozygote
correction or foreign-read contribution independently of the other samples in the batch.

The windowed calculation keeps each parent reference window intact, even when one window
exceeds `SITE_WINDOW`. The effective sample size therefore uses the same informative markers
as a resident calculation. Phase uses the [continuous read weight](painting.md#read-state-tempering)
and its own [fixed-pair history](family_phase.md#read-class-evidence). It conditions on the
released pedigree and cannot feed evidence back into painting.

Implementation: [contracts/phase.py](../../haplotype_reconstruction/contracts/phase.py), [science/painting/emissions.py](../../haplotype_reconstruction/science/painting/emissions.py), [science/phase/component.py](../../haplotype_reconstruction/science/phase/component.py), [stages/phase/tasks.py](../../haplotype_reconstruction/stages/phase/tasks.py), [science/phase/painting_inputs.py](../../haplotype_reconstruction/science/phase/painting_inputs.py), [stages/phase/records.py](../../haplotype_reconstruction/stages/phase/records.py).

Parameters by name: `SITE_WINDOW`, `emission_log_floor`, `divisor_grid`, `EMPTY_COMPONENT_BIN_SITES`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope. For fixed read-class width, a sample takes O(L S²) time without foreign reads
and up to O(L S³) with donor propagation. The retained scalar scores require O(N B S²)
space. Active read tables and donor scratch are bounded by the sample batch.

<a id="fp02"></a>
## fp02 Edge rates and initial terms (label switch, Haldane meiosis switch with protected resets, not-a-copy entry/exit)

Read the label process from the recorded painting transitions (per edge the reset probability, and the destination law: a free label keeps its label with 1 − ρ(1 − π_L) and moves onto L with ρ π_L, [painting pr05](painting.md#pr05)); meiosis-switch rates from map distances and the shared Haldane fraction; and not-a-copy entry/exit from map distances as the exact two-state process (stationary share p = λ/(λ + μ), z = 1 − exp(−(λ + μ) d), entry p z, exit (1 − p) z: the share is the same on every edge and edges compose). A free label's initial term, and the label a not-a-copy stretch draws, follow the destination law. Protected intervals force meiosis resets. The shared rate transform supplies the Haldane formula. The not-a-copy state is the run's shared painting-failure process ([the unexplained copy](observation.md#ux01)): entry at `failure_rate` (`0.2` / M) per Morgan of the working map and mean length `failure_length` (`0.0025` M, giving stationary occupancy `0.0005`, half the `RELEASE_ERROR` margin of `0.001`). Both stay declared at the Pareto knee across opposing failure modes (lab444 D-proc(b)(2), 10 designs plus 2 false-pedigree-edge stress tests): raising `failure_rate` to `0.6`–`2.0` / M pushes occupancy above `0.001` and cuts low-depth call rate by `-5.2%` to `-20.0%`, lowering it (`0.02`–`0.06` / M) worsens `adq` (`+446`–`+751` genotype errors) and low-depth false-edge errors (`54 -> 96`), shortening `failure_length` (`0.00025`–`0.00075` M) breaks false-edge protection (`257x`–`493x` error spike on `core_false_edges`), lengthening it (`0.0075`–`0.025` M) inflates `adq` errors (`+955`), and data-driven empirical or painting-fidelity estimators fail falsification. Initialise linked slots with the stationary copy/not-copy terms and preserve the reset boundary test.


Implementation: [science/phase/inputs.py](../../haplotype_reconstruction/science/phase/inputs.py), [science/shared/recombination.py](../../haplotype_reconstruction/science/shared/recombination.py), [stages/phase/tasks.py](../../haplotype_reconstruction/stages/phase/tasks.py), [science/phase/model.py](../../haplotype_reconstruction/science/phase/model.py).

Parameters by name: `failure_rate`, `failure_length`, `alpha`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp03"></a>
## fp03 Joint objective J, per-sample terms and local gains

Sum each sample’s emission terms in bin order, then each homologue’s transition terms. For a proposed block or pairing move, compute local gain with an accurately rounded sum of after-minus-before terms for exactly the changed rows; no changed row gives exact zero. This local gain decides acceptance. The full objective is a verification quantity and may round differently near a threshold.

Implementation: [science/phase/kernels.py](../../haplotype_reconstruction/science/phase/kernels.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(R B); O(N B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp04"></a>
## fp04 Exact sample block (sources + children's gauge) and its Viterbi tie rule

Solve the sample’s exact source/gauge block with every other sample fixed. Start gauge at zero. At each predecessor stage keep the current source within the tie threshold; the gauge prefers continuity at inner bins. At the final bin prefer the current sources with zero gauge. The retained argument’s score, not the numerical maximum, continues the recurrence. Scan reversal changes only remaining arbitrary preferences. Propagate descendant labels and reset scratch marks after use.

Implementation: [science/phase/kernels.py](../../haplotype_reconstruction/science/phase/kernels.py).

Parameters by name: `tie_quantum`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(G (n0^2 n1 + n0 n1^2 + n0 n1 G)); O(n0^2 + n1^2); O(G |desc| S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp05"></a>
## fp05 Pedigree order, descendant sets and children lists

Compute ancestry depths, require acyclicity and visit ancestors before descendants. Within a depth, use the solve’s explicit index convention. Sort child tracks by their encoded track index and descendant/child solve lists by pedigree rank. These orders determine Gauss–Seidel updates and descendant arithmetic; they are not interchangeable scheduling choices.

Implementation: [science/phase/model.py](../../haplotype_reconstruction/science/phase/model.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N x depth); O(sum_n |desc_n|). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp06"></a>
## fp06 Two-pass initialisation

First solve every sample in index order with both labels free and no child terms, using zero-initialised label incumbents in both conventions. Then revisit linked samples in ancestry order with their parent kinds and no child terms, initially copying parental homologue zero. Apply both passes without a gain check. Initialisation is free-label Viterbi on tempered painting emissions, not a copy of painting MAP tracks.

Implementation: [science/phase/model.py](../../haplotype_reconstruction/science/phase/model.py).

Parameters by name: `tie_quantum`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(B S^3). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp07"></a>
## fp07 Block coordinate ascent sweeps (acceptance, quantum, cap, settled)

Append the starting objective, then sweep samples in pedigree order. Save affected rows, solve/apply the block and accept only a local gain strictly above the gain quantum; otherwise restore. Later blocks see accepted updates. Append the objective after every sweep. No accepted block means settled; reaching the cap with acceptances means unsettled. The reported component requires both solves’ final sweep calls to settle.

Implementation: [science/phase/model.py](../../haplotype_reconstruction/science/phase/model.py).

Parameters by name: `gain_quantum`, `max_sweeps`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(B S^3); O(B (1 + A_n)); O(N B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp08"></a>
## fp08 Parents' pairing joint moves, solve loop and pairing ambiguity

After initial sweeps, enumerate eligible unlinked parents and their double-switch junctions once per pairing pass. Swap the parental suffix, propagate and re-solve children in rank order, then keep only a strict gain above the maximum of pairing odds and gain quantum. Restore rejected moves and record final-state ambiguity. Accepted passes trigger more sweeps; reaching the pass cap adds a keep=False pass so ambiguity is measured without another update. Compute pairing odds from the posterior parameter, never a rounded literal. For overlapping descendants after the bounded set of child re-solves, a forced copy-track flip gives a feasible improvement. A negative forced score cannot exclude a better alternate configuration. Those unverified junctions remain ambiguous.

Implementation: [science/phase/model.py](../../haplotype_reconstruction/science/phase/model.py).

Parameters by name: `set_posterior`, `gain_quantum`, `max_sweeps`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n_children B S^3); O(B (1 + A_p)). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp09"></a>
## fp09 The two convention solves (default reverse=False and mirror reverse=True)

Run default and mirrored convention solves independently. The mirror reverses within-depth visits, nonincumbent tie scans and ascent descendant order, while retaining initial label/copy incumbents, gauge preferences, thresholds and first-pass sample order. Agreement always releases the default solve’s orientation, even when the run’s reporting convention is reversed.

Implementation: [stages/phase/tasks.py](../../haplotype_reconstruction/stages/phase/tasks.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: Two independent ascents with shared immutable emissions; release evaluates both final states.

<a id="fp10"></a>
## fp10 Identity junction candidates and withheld joins (pin test)

At a switch-zone boundary the exterior message represents a bin centre. The step into the zone uses the interval from that centre to the first refined site, and the reverse step uses the last refined site and following centre. Both read the cumulative genetic map at the two endpoints. A protected interval anywhere on that step resets meiosis to one half. The free copying reset still follows genetic distance.

Find shared identity-junction candidates by distinct switching samples, counting a sample once even when both tracks switch. The linked criterion requires distinct linked samples. Its binomial trial population counts each copied slot once if switching from either parental homologue to the other across the edge could give the candidate pair. The all-label criterion counts copied slots where either such switch changes the label. Both use the full independent switch probability for every eligible slot, so the tail bounds the chance of observing those switches conservatively where only one direction could qualify. The linked score tapers over one decade on each side of the binomial threshold in log space. Both linked criteria use the same switch observations, so use their maximum. A confirmed free-track nomination has unit weight.

Pool positive pinning log likelihood ratios from distinct parents. Two slots of the same parent share evidence and use the stronger value. Multiply candidate support by the logistic weight for insufficient pinning, centered on `junction_pin_nats`. Withhold a join when that product exceeds one half in either solve. These are working support scores, without a probability calibration. At unit support, meeting the pin threshold preserves continuity. Children cannot pin their parent. Painting ties cannot bridge a withheld join.

Implementation: [science/phase/junctions.py](../../haplotype_reconstruction/science/phase/junctions.py), [science/phase/model.py](../../haplotype_reconstruction/science/phase/model.py).

The pinning flank walks symmetrically outward from the junction edge while parental labels stay put, always inspecting the immediate edge bin and continuing while either within the Morgan flank (`dm <= junction_pin_morgans` = `0.02` M = `2.0` cM, `dbp <= junction_pin_max_bp` = `2_000_000` bp = `2` Mb, and `< junction_pin_max_bins` = `200` fine bins) or still below the sparse-map site floor (`flank_sites < junction_pin_min_sites` = `1000` painted sites and `dm <= junction_pin_max_morgans_sparse` = `0.25` M = `25` cM, with a physical cap that grows smoothly from one to ten times `junction_pin_max_bp` as genetic distance increases). Recomputed phase emissions use each sample's reference-window divisor from `PhasePainting.window_index`. The minimum taper encountered so far bounds each subsequent bin’s influence. A later hotspot cannot restore support across an earlier gap.

Parameters by name: `junction_min_samples`, `junction_pin_nats`, `junction_pin_morgans`, `junction_pin_max_bp`, `junction_pin_max_bins`, `junction_pin_min_sites`, `junction_pin_max_morgans_sparse`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N B); O(candidates x N); O(window S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp11"></a>
## fp11 Painting tie boundaries

At consecutive painting chunks compare direct and swapped continuation by the lexicographic pair of label changes and allele-visible changes. Treat every case except strictly better direct continuation as a tie boundary. Map it to the next site’s bin and retain only internal boundaries of samples with no linked slot. A sample with one released parent does not receive this free-sample tie rule.

Guarded ambiguity gaps. A released → locally-unresolved → released run of a sample would otherwise always be a tie: the unresolved stretch changes the released tracks on both sides, so the direct and swapped continuations change equally. Inside a guarded gap (`guarded_gaps`: a maximal run of bins where either track has status in `{LOW_POSTERIOR_ABSTENTION, LOCAL_ALLELE_EQUIVALENCE, SWITCH_INTERVAL}` and neither track is in `{BACKGROUND, UNANCHORED_TRAJECTORY, INELIGIBLE_NO_EVIDENCE}`; homozygous `SINGLETON_NAMED` bins are never included), the scan reads the painting's decoded classes (`ComponentPainting.paths`, the Viterbi state of each track; status, candidate rows and label as the release would give a stage-1 class) instead of the released ambiguity, but only when the gap's cross-gap orientation is strictly supported: the gap lies inside the component (a non-gap bin on each side); both tracks of both flank bins are released with candidate rows, and the two tracks of each flank share no row (the copies are distinguishable); the flank-to-flank ordered continuation is strict (the direct pairing of the flank tracks keeps a different number of candidate-row continuities than the swapped pairing); and both phase solves (default and mirror; for a linked sample the labels its family chains give it) carry the flank tracks' rows on their two homologues in that same orientation and not the other. Even inside a bridged gap, substituting `ComponentPainting.paths` still passes through `coalesce_chunks` and `tie_boundaries`, so any genuine switch or homozygous tie inside the decoded path still emits a forced break. The guard requires exactly the default and the mirror solve, and raises an InvariantError otherwise. Every other gap keeps its released tracks, and the candidates, the direct-versus-swapped criterion, the component boundaries and every other cut are unchanged; the decoded classes enter only the tie scan, whose boundaries are also the painting frames of local-phase withholding ([fp20](#fp20)). An unchanged decoded pair across a gap whose orientation the data do not support keeps its two boundaries.

Implementation: [science/phase/painting_inputs.py](../../haplotype_reconstruction/science/phase/painting_inputs.py), [science/phase/component.py](../../haplotype_reconstruction/science/phase/component.py), [stages/phase/records.py](../../haplotype_reconstruction/stages/phase/records.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N x chunks x K); the gap guard O(N x gaps x K) after the solves. These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp12"></a>
## fp12 Per-sample forced-break assembly and break counters

Union painting ties, withheld joins and ambiguous pairing boundaries from both solves for each sample. Pairing boundaries propagate to the parent and its children. Track tie-only cuts separately so the child-anchored gate can bridge only those. Count overlapping break reasons without double-counting the specified join category. These forced breaks bound phase and meiosis release.

Implementation: [stages/phase/tasks.py](../../haplotype_reconstruction/stages/phase/tasks.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N x breaks). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp13"></a>
## fp13 Released site axis, site bins and state alleles

Align refit panel positions to the evidence axis and painting bins. Release only refit sites lying inside a painting bin. A named state has an allele only when all its class rows are called and agree; BACKGROUND stays unknown. Other evidence sites keep missing calls. Retain component geometry even for components skipped by inference so later chain columns stay aligned.

Implementation: [science/phase/inputs.py](../../haplotype_reconstruction/science/phase/inputs.py), [stages/phase/tasks.py](../../haplotype_reconstruction/stages/phase/tasks.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(L + S m). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

### Site-specific wrong-allele reads

Family phase estimates a recurrent wrong-read rate at each QC-kept site, using the
painting's label posterior and the original founder panel (4.36). At the site's bin each
stored top faithful pair (`pair_states` / `pair_masses`) whose two states have known
alleles (the common allele of a state's rows) is painted with the dosage of those
alleles; `w_0`, `w_1` and `w_2` are the masses painted 0, 1 and 2 copies of ALT, and
`w_u = 1 − w_0 − w_1 − w_2` (pairs with an unknown allele and the remainder, 1 − the
stored top masses: other pairs and every panel-error state) has an unknown painted
dosage. Only cells with painted homozygote mass and reads enter the fit. Libraries
excluded by sample QC supply no fitting evidence. If a library has contamination
correction weight $w$, its log likelihood ratio contributes with weight $1-w$.
Changing even one row still requires recomputing its cached emissions.

A part painted `d` averages the cell's genotype likelihoods against a working prior that
assigns weight `1 − ε` to `d` passed through the allele-misread channel and weight `ε`,
the painting's outlier rate, to the existing cohort genotype distribution, giving its
marginal likelihood `L0_d` under the clean law and `L1_d` under an alternative; the
unknown part uses the cohort distribution alone (`L0_u`). As with a released
heterozygote, the painted-heterozygote and unknown parts carry no site evidence (their
likelihood is the same under both hypotheses), so the cell's likelihood ratio is
`(w_0 L1_0 + w_2 L1_2 + C) / (w_0 L0_0 + w_2 L0_2 + C)` with `C = w_1 L0_1 + w_u L0_u`.
Each part counts in proportion to how well it explains the reads: a cell whose reads a
painted heterozygote explains far better than its painted homozygote gives a site error
little support even when the homozygote holds most of the mass. A cell painted homozygote
`d` with mass 1 keeps `L1_d / L0_d` exactly. The release level of the painting is not
read: a pair in the [0.9, 0.99) posterior band (4.75 % wrong on the 4.35 benchmark) does
not enter as a certain homozygote, and a bin below the evidence release still contributes
its painted mass. The family phase requires the pair masses: every painting it reads stores
them, and it has no reading of the released labels as a point mass. The one product made
without pair masses is the reference decode, which pedigree preparation reads and the
family phase does not.

Each alternative changes one homozygote's wrong-read probability from the fitted
library rate `e` to `e + (1 − 2e)h`. The opposite homozygote and the native
heterozygote balance and dispersion retain their original laws. The slab gives
equal weight to both directions and the eight dyadic values of `h` from
`1/1024` to `1/8`. Family phase sums the log likelihood ratios over eligible
libraries, fits the slab prevalence by maximizing the contig's marginal
likelihood, and weights the slab by the logistic transform of its Jeffreys marginal
log Bayes factor under a Beta(1/2, 1/2) prevalence prior. A zero fitted prevalence
leaves the clean law in effect. For each site the two directional alternatives retain
their conditional mean rates. The reported direction requires a strict posterior
majority. Likelihood updates average both directions with the original likelihood,
so a near tie does not switch all evidence to one direction.

The calculation costs O(N L (P + R)) per contig for N libraries, L kept sites,
P stored pairs per bin and R alternatives. The rates are conditional on the painting
and cohort frequencies, which can themselves use the focal reads.

For partially corrected libraries, multiply the site-error mixture masses and
the ordered read-yield contribution by the remaining clean fraction $1-w$.
The rest stays with the library's existing genotype likelihoods. Use the same
weight in carrier evidence and own-read subtraction, switch-zone inference,
transmission evidence and release. Fully corrected libraries keep their
corrected likelihoods.

Implementation: [science/phase/site_error.py](../../haplotype_reconstruction/science/phase/site_error.py), [stages/phase/tasks.py](../../haplotype_reconstruction/stages/phase/tasks.py).

Parameters by name: `site_error_rates`, `site_error_direction_posterior`, `SITE_ERROR_BATCH`, `SITE_ERROR_BISECTIONS`, `SITE_ERROR_PREVALENCE_BOUNDARY`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

<a id="fp14"></a>
## fp14 Panel-allele uncertainty (prior, carrier evidence, flips, own terms)

Form the chromosome-wide allele prior from all called refit cells, clipped to `prior_bounds` (`PRIOR_BOUNDS`, default `(0.01, 0.99)`). Keeping the `0.01 = 10 * RELEASE_ERROR` floor enforces `|logit_prior| <= 4.595 < 6.907 = RELEASE_LOG_ODDS` so the chromosome-wide prior alone can never release a zero-other-carrier founder allele (lab444 A-misc: contig ALT share lies in `[0.2666, 0.3752]` across 6 saved runs, making `(1e-4, 1 - 1e-4)` through `(0.05, 0.95)` identical on real workloads, while loosening to `(1e-4, 1 - 1e-4)` on extreme skewed contigs breaches `RELEASE_ERROR` with zero carriers and halves low-carrier true-ALT recall). Accumulate robust carrier evidence from solve-MAP labels, excluding founder-excluded samples, in fixed site chunks and homologue-then-sample order. Convert it to capped allele-flip uncertainty; unknown alleles have no flip correction. Remove the released sample’s own terms by subtraction before its site model. Resident/windowed routes preserve the same float32 evidence inputs and float64 accumulation.

Implementation: [science/phase/allele_evidence.py](../../haplotype_reconstruction/science/phase/allele_evidence.py).

Parameters by name: `FLIP_NEGLIGIBLE`, `FLIP_CEILING`, `prior_bounds`, `PRIOR_BOUNDS`, `EVIDENCE_CHUNK`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N m); O(m); O(S m). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp15"></a>
## fp15 Block posterior (forward-backward), label-pair posterior and chain marginals

Compute the exact conditional block forward/backward posterior with gauge starting at zero and any anchor mask enforced in both directions. Sum gauge and other-slot states in declared row order, applying the small-log-mass cutoff without renormalisation. Release uses topological depth/ascending-index descendant order in both solves, independent of workers. Retain chain probabilities as float64 until release tests, casting only stored support.


Implementation: [science/phase/kernels.py](../../haplotype_reconstruction/science/phase/kernels.py), [science/phase/release_kernels.py](../../haplotype_reconstruction/science/phase/release_kernels.py).

Parameters by name: `LABEL_SWITCH_MINIMUM`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(B (S + 2)^3 G). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp16"></a>
## fp16 Site model (ordered allele posteriors per site)

For each known label pair, weight its ordered allele prior, including per-copy panel allele uncertainty, by the misread-projected likelihood in the retained branch. Each homologue departs independently with probability e = 1 − √(1 − ε) to an allele drawn from the site's cohort ALT frequency, so the pair departs with probability ε; any departure uses the raw likelihood. A departure (a label error shorter than a bin, a conversion, a mutation, a read artefact) touches one homologue, so with exact panel alleles a heterozygote whose reads and labels agree takes the wrong orientation only through two departures (per-copy panel allele uncertainty adds reversals through panel flips). A pair redrawn from the cohort genotype law with random orientation would put a floor of about ε·pq on the wrong orientation of every heterozygote: on known truth such a posterior was conservative by two orders of magnitude on short reads, and the [release](release.md) at the error budget withheld a third of correctly phased heterozygotes. The resulting posterior is over actual alleles. Preserve exact-zero grouping: unchanged pairs, one-flipped-label sides and individually normalised two-flipped pairs are accumulated in their specified order. Skip unknown pairs or nonpositive normalisers. Validate posterior settings against the certainty an ideal heterozygote witness attains (a guard that such a witness can pass, not a bound on every site). Sites are independent conditional on the block posterior, but the block remains pedigree conditioned.

Implementation: [science/phase/kernels.py](../../haplotype_reconstruction/science/phase/kernels.py), [science/phase/release_kernels.py](../../haplotype_reconstruction/science/phase/release_kernels.py).

Parameters by name:. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(m S^2); O(m (4 + 4F + F^2)); O(K^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp17"></a>
## fp17 Genotype and per-site phase calls

Call genotype from the unanchored genotype posterior, with the lower genotype winning an exact maximum tie and an inclusive call threshold. Use the ordered posterior to phase called heterozygotes at its own inclusive threshold. A strict P10 advantage gives reversed allele order; otherwise retain P01 order even for an unphased heterozygote. Uncalled sites remain missing and frame uncertainty is explicit.

Implementation: [science/phase/release.py](../../haplotype_reconstruction/science/phase/release.py).

Parameters by name: `genotype_posterior`, `phase_posterior`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(m). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp18"></a>
## fp18 Gauge-sample anchor partitions and orientation-certainty set ends

For an unlinked sample without child tracks, partition at hard cuts and choose the strongest confident heterozygous anchor in each interval. Search the posterior even when the decoded path is entirely homozygous. Rank by posterior label heterozygosity plus small contributions from the log of one plus effective witness count and dominant unordered pair probability. Break ties by nearest interval midpoint and solve direction. Anchor so that homologue 0 carries the label ranked first. Keep half weight for each same-label pair at the anchor to match the half retained for each distinct pair, in both extensions of the chain. Labels are ranked by how closely their panel alleles at the anchor bin match homologue 0 of the bin's most probable label pair taken in label order: over the bin's sites where that pair's two alleles are known and differ, sites matching its first allele minus sites matching its second, with unknown alleles counting for neither. Equal scores keep the pair's first label first and its second label last among the labels that score as they do, so a label carrying the same alleles never splits a pair label across homologues; other ties go by label index. Where the pair's alleles never differ in the bin, the alleles give no frame and labels are ranked by index. The ranking is a strict total order, so the anchor is still a gauge: unordered posteriors, genotype calls and missingness are unchanged, and the most probable pair keeps its label order. The ranking fixes the allele frame where the anchor's posterior splits between pairs that share a label in swapped sorted positions. Ranking by label index alone would put that label on opposite homologues there, and the mixed frame would end the set at the next tested bin and at every re-anchor after it. Where no posterior mass sits on pairs that the ranking orders against label order, the anchor selects the same mass as ranking by label index. End the set at the first later sufficiently heterozygous bin losing orientation certainty; NaN certainty does not trigger that stop. Include pre-anchor bins in the anchored partition and compute orientation medians over whole bins. The orientation certainty uses the release's site model ([fp16](#fp16)) with no departure: the candidate label pairs, their panel-allele flips and the allele-misread channel. A departure moves one homologue off its label at one site. It says nothing about which homologue carries which label, the frame the set continues, and an isolated one is absorbed by the median over the bin's witness sites; the per-site phase calls keep it ([fp17](#fp17)). A heterozygous witness whose label pair is certain and carries no flip therefore has certainty exactly 1 at any misread rate, so `set_posterior` needs no ceiling check, and the statistic falls below it only through the label-pair posterior and the panel-allele flips. The statistic is a decision statistic, not a calibrated probability that the set is right. The median runs over the bin's witness sites, the sites confidently heterozygous under that model. With no departure a site is heterozygous only where a candidate label pair, or a flip of a panel allele, makes it so, so every such site is evidence about the frame. Until 4.36 the statistic used a declared departure of 0.001 against a uniform genotype (4.20's working value; in 4.21 the release's pair-level redraw capped every common heterozygote near 1 − εpq, and 4.32 replaced that law with per-homologue departures) and dropped the sites that the labels alone make homozygous. On 64 contigs of the 30 simulated 4.35 designs (two per design, five of adq and three of f3c) the statistic without departure gives 10,260 phase sets against 10,420 with 0.001, 767 switches (48 long) against 767 (48), and 86 continuations across a true switch against 90. The run's own ε in its place adds 5.7 % phase sets (k16b, ε = 0.0087: +83 %) and removes no switch. A bin without a witness is untested. A partition without an anchor releases no phase. After each anchor, forward lookahead starts at one bin and doubles after a piece passes the continuation test, up to the bounded work per piece. Each bin uses the same posterior recursion.

Implementation: [science/phase/release.py](../../haplotype_reconstruction/science/phase/release.py).

Parameters by name: `phase_posterior`, `genotype_posterior`, `set_posterior`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(m_partition S^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp19"></a>
## fp19 Children-anchored painting-tie gate (B)

For an unlinked sample with children, check up to four witnesses on each side of a tie-only cut, with distance weights halving per extra bin. Each witness contributes its effective heterozygous mass up to one. A bin without evidence may allow continuation, but it cannot support a bridge. Shrink each flank with less than one effective witness toward equal odds of the two orientations. Bridge only when both flank scores meet the set threshold. Each solve decides separately and agreement keeps any break either retains. Linked samples and gauge-only samples do not use this gate.

Frame anchor (4.36). The homologue order of an unlinked sample with children is a convention that only its children's chains tie to its alleles, so uncertainty about that order is no uncertainty about the phase of its sites relative to one another. Read in absolute order it was: with one weakly informative child, the mirrored configuration (the order reversed and the child copying the other homologue throughout) costs only that child's tempered emissions, 0.3 to 0.6 % on the bc8 designs, enough to leave every heterozygote of such a sample below `phase_posterior` (bc8 and bc82 F1s with one linked child were wholly unphased). In each interval between the sample's forced breaks other than painting ties, the ordered posteriors are therefore those relative to its frame at the interval's strongest confidently heterozygous bin (P(heterozygous) ≥ `phase_posterior`), the anchor: P(M) post(·|M) + P(M′) swap(post(·|M′)). M keeps each pair of distinct labels in its more probable orientation at the anchor (a pair whose two orientations are exactly equally probable keeps the gauge's, fp18's ranking, as for a sample without children), M′ holds the other orientations, P(M) and P(M′) are the shares of the chain's partition function restricted to each at the anchor, post(·|M) is the posterior of the complete chain so restricted, and swap exchanges the homologues. This is the exact posterior of each bin's label pair relative to the anchor's frame, so the released relative phase never exceeds the model's probability. Where the chain given M′ mirrors the chain given M (one child, constant labels) it equals the chain conditioned on M; where the children orient part of the interval independently of the anchor (across a painting tie, or across a label change on a homologue the sample's own transitions leave uncertain), that part keeps its uncertainty relative to the anchor and is not released in the anchor's set. It can also withhold a few sites that the absolute posterior released, where the anchor's own frame is less certain than theirs. An interval without an anchor keeps the unconditioned posterior. Genotype calls stay those of the unconditioned posterior. The tie gate above reads the posterior relative to the anchor. Cost: one more restricted backward and forward pass per interval where M′ carries mass. Replays of saved 4.35 runs: phased share of true heterozygotes bc8 chr1 0.942 → 0.991, chr20 0.944 → 0.999; bc82 chr1 0.920 → 0.9998, chr20 0.904 → 0.995; adq chr1 0.941 → 0.968; sr003 0.996 → 0.998, ti2 0.981 → 0.983; famhsc and k16b unchanged; switch errors, set-aligned errors and genotype calls unchanged on all nine contigs; samples with several children lose 1 to 19 phased true heterozygotes against 4.35 in 13 sample-contig cases (bc8, bc82) (the anchor's own frame uncertainty).

Implementation: [science/phase/release.py](../../haplotype_reconstruction/science/phase/release.py).

Parameters by name: `set_posterior`, `genotype_posterior`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(m S^2). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp20"></a>
## fp20 Agreement of the two solves and phase-break encoding

For a child with two fitted incoming parents, test consecutive fully copied bins with different child labels when
at least one intervening bin has equal child labels. The passage is eligible when complementing both source indices
at either anchor reverses the ordered label pair there. In each solve, fix the parental diplotypes and the child's
copy/noncopy skeleton. Sum over four source pairs from uniform initial indices using the existing meiosis switch
rates. A transition touching a noncopy bin resets that slot to uniform and its fitted label is used in that bin.
Multiply the child's per-site genotype likelihoods, using the refit alleles, own-term-corrected flip probabilities
and shared observation likelihood, including allele misreads and the cohort redraw. A site with any uncalled candidate allele contributes neutral evidence to every state.
Forward and backward messages include both flanks. At the anchors restrict states to the fitted unordered pairs
and compare path mass for matching versus differing endpoint reversal bits. If the log odds fall below the logit of
`set_posterior`, add two breaks, one at the first interior bin after the left anchor and one at the right anchor, so
that the uncertain interior becomes a phase set of its own and is joined to neither flank. The calculation uses independent site factors conditional on the
fixed tracks and skeleton. Per child and solve it uses O(B + m) work and O(B) additional storage with the existing
own-term correction. Independent releases use the stage's thread map.

Require genotype agreement across the two solves and retain the default solve’s calls where they agree. A heterozygote is eligible for phase when both solves determine its frame. Union break bins, then split wherever the relative flip between consecutive phased sites changes within a set. The first site is implicit. The native set preserves orientation up to one global flip.

Propagate noncopy support \(U\) separately for each solve, homologue and bin. Unlinked slots have zero support. In parent-before-child order, let \(q_0,q_1\) be the linked slot’s two conditional copy probabilities and \(U_{p0}, U_{p1}\) the corresponding parental supports. Compute \(U = (1 - (q_0+q_1)) + q_0 U_{p0} + q_1 U_{p1}\). The products of conditional marginals approximate support along the observed ancestry. Take the smaller of the two solves' maximum slot supports. A cubic taper assigns full noncopy weight at `phase_posterior` and zero weight at ten times its tolerated residual copy mass, with the lower endpoint bounded below by one half.

Within a native set and painting frame, sum posterior mass for each allele order at phased heterozygotes. Each stored pair is placed on the decoded tracks by the order that keeps more of the decoded pair. Equal placements supply neither order. Pooled states use their known allele fractions. Products without pair masses read the released singleton rows.

Scan from each end. A low-support bin extends the flanking evidence with exponential decay in the nearer parity mass. A high-support bin carries that flank through the noncopy tract. At intermediate weights, propagate both contributions in proportion to their weights. Empty bins carry support but add no votes. Withhold phase locally when both flanks agree and the interior bin supplies enough opposing evidence. Keep the called genotype and the native set boundaries.

Implementation: [science/phase/transmission_passages.py](../../haplotype_reconstruction/science/phase/transmission_passages.py), [science/phase/agreement.py](../../haplotype_reconstruction/science/phase/agreement.py), [science/phase/component.py](../../haplotype_reconstruction/science/phase/component.py).

Parameters by name: `set_posterior`, `phase_posterior`, `ORIGIN_BIN_BATCH`. The second controls only the scratch size of the parallel origin scan. See the [generated parameter reference](../reference/parameters.md).

Cost and scope: O((N + E)B) for N samples, E observed edges and B bins, plus marker scans for painting-eligible samples with high support (O(P) per marker, P = PAIR_MASS_TOP). The mask reuses painting tie comparisons of at most O(K) per track boundary. Independent bin batches and sample releases use the stage’s budgeted thread map.

<a id="fp21"></a>
## fp21 Meiosis-chain release (set-start resets, cross-solve alignment, chain arrays)

Reset chains at component starts, near-half meiosis rates and either sample’s phase-set starts; an interior-bin start also blocks that bin. For an unlinked parent, align mirror gauge within reset segments, blocking mixed alignment. Block remaining parent-label disagreement. Test both float64 copy probabilities at the inclusive phase threshold and release a source only when aligned solves agree. Store the minimum cross-solve maximum support as float32 where released and zero elsewhere. Skipped components retain missing source and reset geometry.

Implementation: [science/phase/agreement.py](../../haplotype_reconstruction/science/phase/agreement.py), [science/phase/component.py](../../haplotype_reconstruction/science/phase/component.py), [stages/phase/tasks.py](../../haplotype_reconstruction/stages/phase/tasks.py).

Parameters by name: `phase_posterior`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(E B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp22"></a>
## fp22 Storage routes and release scheduling (resident/windowed, serial/pooled, spool, mapped outputs)

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Choose resident or windowed likelihood storage by the declared dimension rule. Keep whole-bin orientation medians, fixed carrier-evidence chunks, identical input casts and indexed sample writes on both routes. Per-sample release may run independently, with the same fixed descendant order for both solves. Storage buffers and worker count cannot change calls, phase sets or chains.


Implementation: [science/phase/window.py](../../haplotype_reconstruction/science/phase/window.py), [store/mapped.py](../../haplotype_reconstruction/store/mapped.py).

Parameters by name: `SITE_WINDOW`, `EVIDENCE_CHUNK`, `WINDOW_BYTES`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Resident evidence is O(N L); window storage bounds the live site axis while released calls and E-by-B chains remain required.

<a id="fp23"></a>
## fp23 Product record, stage identity and resume

Publish one typed PhasedSamples product per contig, binding painting, refit, sample order, breakpoints and the exact ParentEdges conditioning digest. Require matched component order and schema. Reuse only a compatible complete publication; a completion marker alone is insufficient. The stage supplies an optional storage-free `PhaseWorkspace.memo(unit, compute)` capability. For each painted component, it commits the two solved models and parents (`solve`), both solves' releases in fixed consecutive storage batches (`release/b`), then the assembled component (`component`). The memo's noncomputing `lookup(unit)` loads any stored batch subset before release work starts. All pending samples from both solves share one concurrent map and the task's CPU authority, including elastic interval threads. When the last sample in a batch finishes, `save(unit, value)` publishes that batch immediately. Batches may complete and be stored in any order; the returned releases retain canonical sample order. Storage batches never partition scheduling. Without the capability, the original computation path runs. A solve's internal sweeps remain indivisible.

Partial records live in `<contig>.ckpt.phase.partial` beside the contig checkpoint in the run's checkpoint root, independently of scratch. The ordinary container protocol publishes each complete unit atomically and recovers torn tails. Keys and identities bind the full task derivation (inputs, parameters, code and numerical policy), component, unit, batch and batch size; a different derivation is ignored. Codecs preserve exact array values and dtypes, transition logs, pedigree orders and both solves' histories. Execution callbacks and thread scratch are recreated.

`PHASE_RELEASE_BATCH = 16` in [stage parameters](../../haplotype_reconstruction/stages/phase/parameters.py) is measured in samples: fixed consecutive blocks of canonical sample order, with a shorter final batch, for both solves together. It amortises durable writes and bounds the work lost within each incomplete storage batch, independently of cores and workers. Batch size enters partial identities, with no change to scientific decisions. The task log reports the number of intermediate units reused.

The final contig record is published last. The stage completes its marker and fully decodes the final product before removing its partial container. A retry after a crash between final publication, marker creation and cleanup completes those steps without repeating science. These files are pipeline-owned restart intermediates; keeping or removing scratch does not affect their lifetime. Resident and windowed routes share the same unit identities and exact outputs.

Implementation: [stages/phase/tasks.py](../../haplotype_reconstruction/stages/phase/tasks.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: the final product stores O(N L) calls and O(E M) chain values. The partial container additionally retains both solved model states, every release batch and the assembled component until final readback. Serialization and durability add stage work; the scientific iteration and candidate limits remain the named parameters above.

<a id="fp24"></a>
## fp24 Diagnostics and summary fields (coverage; no always-zero frames)

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Report history_steps as objective-history length minus one, including repeated starting entries from later sweep calls. Preserve coverage as merged eligible painting spans, separate from chain evidence; recombination does not read it. Record settled status, pairing/junction counts, called alleles and phase sets without feeding them into another fit. Obsolete always-zero display and decoder frames are absent from the product.

Implementation: [contracts/phase.py](../../haplotype_reconstruction/contracts/phase.py), [stages/phase/tasks.py](../../haplotype_reconstruction/stages/phase/tasks.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="fp25"></a>
## fp25 Full-objective enumeration and threshold reference checks

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Independent tests enumerate small block-path objectives, including blocks with children in both conventions, and compare the selected path with the full objective. Separate threshold tests check the strict block-gain and pairing-keep predicates. Production computes local row differences; it does not run a per-move full-objective verification wrapper.

Implementation: [science/phase/model.py](../../haplotype_reconstruction/science/phase/model.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N B). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.
