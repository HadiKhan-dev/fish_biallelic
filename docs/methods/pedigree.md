# Pedigree scoring and release

Pedigree inference compares no-, one- and two-observed-parent states using painted ancestry, raw read evidence and genome-wide consistency. Every other sample is a candidate parent; names supply no biological prior. N is samples, C contigs, B bins, M selected markers, S source states, T admitted parent pairs and A configuration rows. Tempering, composite scores, projected source bridges, the bounded M2 panel and loopy family corrections are explicit approximations. Resampling supports and released edges remain distinct from complete best guesses.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="material-units"></a>
## Material units and regimes

Pedigree preparation, map-scale frames and projected evidence read painting/refit_reference: the reference-resolution painting decoded again on the founder refit's founders (stage repaint, which runs in the pedigree step after every contig's refit). The order is painting -> founder refit -> second painting -> pedigree; the refit keeps the original painting as its input and never reads the second one. The second painting's record identity binds the reference painting's identity (hence the final assembly, the evidence, the working map, the run calibration and the fine painting) and the refit's. Both resolutions share the fine label-continuity outcome and the estimated contig genotype-outlier mass; reference-resolution copying chains are fitted separately. All pedigree bin constants keep their reference-bin units.

**Observation law from the refit on (4.34).** Every likelihood the pedigree reads (source emissions, the children's
markers and read terms, BACKGROUND's conditioned allele, the exclusion statistic, the map-scale frames) passes the
[allele-loss channel](observation.md#ob02) at the run's site rates ([refit fr09](refit.md#fr09)), the same law as the
repaint it reads; a missed heterozygote's REF-only reads then count as weak evidence against the variant, and its read
class factors are those of dosage 0. At sites with $m=0$ (all sites of a run without hard sites) nothing changes.

The pedigree decides by the amount of material, never by a count of chromosomes, contigs or components.
The genome axis is the working-map coordinate of every scored painting bin: contigs in configured order, painting
components in map order. For a component's selector probabilities theta, each boundary adds the Haldane distance
`-0.5 * log(1 - 2 * min(theta, 0.499999))`; the component's first bin sits at the running offset of the components
before it, so gaps between components (and half-bins at their ends) count nothing. U, the run's material, is the
last coordinate: the working Morgans of its informative components. The configured map is used whether or not its
rate is declared measured; a wrong rate scales U, and with it every cut below, by the same factor. Painting
fragmentation can move U: a gap between painted components counts nothing.

The axis is cut into consecutive units of 1 working Morgan (`MaterialParameters.unit_morgans`). A final piece shorter
than 0.5 Morgan (`tail_morgans`) joins the unit before it, so a run holds round(U) nominal units. A bin belongs to
unit min(floor(x), last); a bin exactly at a cut belongs to the unit on its right; empty nominal units are omitted.
Units may straddle components and contigs: chromosomes assort independently, so a straddling unit is no more
dependent on its neighbours than a unit inside one chromosome. Unit composition depends on the configured contig
order, a deterministic convention.

The regime reads U alone and is chosen before score tasks, uniformly for every child:

- U < `assessable_morgans` (5): a completed `not_assessable` pedigree: unresolved states, count bounds [0, 2], no
  edges or counts, no best guesses and absent fit diagnostics.
- `assessable_morgans` <= U < `standard_morgans` (12) uses the low-material regime with exposure and
  informative minimums of one unit.
- U >= `standard_morgans` uses the standard regime with exposure and informative minimums of three units.

The low-material regime requires configuration and parent bootstrap fractions of at least 0.95 and a
leave-one-unit-out (LOBO) fraction of 1.0. From `standard_morgans`, the cutoffs are 0.7 for configuration and
parent bootstrap and 0.8 for LOBO. See the [pedigree release rule](#pd18).

Every unit counts one in exposure, the informative minimums, the bootstrap and LOBO, whatever its length.
Units of one chromosome are correlated at lag one (adjacent 1-Morgan units 0.12 to 0.22 for relatives, lag two at most
0.04), so one 10-Morgan chromosome in ten units holds about 7.3 to 8.2 effective units. The cuts come from an
empirical calibration using the previous regime-specific release rules. The calibration simulated 60 genomes of
single chromosomes from 0.5 to 15 Morgans across six cohort designs (complete families, small families, mixed,
backcross, random half-sibs and a parent-free sib-rich design) at depths 1 and 5. With the configured map equal to
the generating map, it compared each U band with multi-chromosome genomes of at least 15 Morgans.

- Below 5 Morgans the former low-material rule released non-parents in mixed-family designs (12 of 971 releases at 3.5 to
  5 Morgans, none of 600 at 5 to 7) and in small families; from 5 Morgans every design passes.
- Below 12 Morgans the former standard rule released more non-parents than at 15 Morgans and above in small families
  (about 2 % against 1.45 %) and more edges in the parent-free sib-rich design (0.1 to 0.5 per 100 parentless
  children against 0.03); from 12 Morgans no design shows an excess. The tests have little power per design near
  the cut (0.1 to 0.4): these are the cuts the data support, not demonstrated equivalence.
- In designs with sequenced parents the former low-material rule released no non-parent in 74,328 releases from 8
  Morgans, at 0.5 to 3 points lower recall than the former standard rule.

Limitations of the rule:

- **The cuts are in true Morgans and the rule reads the working map.** U is measured on the map the run uses (the
  map file, else `rate_cm_per_mb`), whether or not the rate is the organism's. A map k times too long scales every
  cut down by k in true Morgans: with a configured rate 2.5 times the true one, 12 configured Morgans are about
  4.8 true Morgans, where the former standard rule released relatives as parents (a sib-rich parent-free design read
  on such a map with the cut at 9.5 released 4.5 edges per 100 parentless children). The cuts hold only on a
  working map in true Morgans: a measured map or a correct genome-wide rate. Since 4.19 the painting-based
  estimate of the fallback rate guards the regime ([map scale](#map-scale)): by default a call is released only when
  the configured map's and the estimated map's regimes both release it.
- **Sib-rich parent-free designs.** In an end-to-end check of the former rules (64 cells spanning 10 to 15
  Morgans), a parent-free design released one non-parent through the primary release rule (1.7 edges per 100
  parentless children). A small-family design at depth 1 and 13 Morgans released one wrong zero-parent call.
- Long single chromosomes and sib-rich parent-free designs remain the least tested inputs; unit composition and the
  orientation cap read the same working map.

Each contig's score task scores its pieces of the genome units (a piece is a maximal run of one component's bins in
one unit) from the barrier's cut list, computed from every informative prepared layout; the score identity binds the
contig's offset, last unit, cut list and genome-wide uniform-fallback flag, and the screen identity binds every informative contig's preparation, so a
change in an earlier contig re-scores the later ones. Forward log increments are credited per bin without restarting
chains; junctions use the component's traced minimum-switch schedule; transmission keeps its whole-component
four-state filter; so every piece field is a sum of per-bin increments and the stacking sums pieces into units
exactly. Retained M1 uses raw piece scores. Other identities share the child's floor
`M0_unit + bins_unit / bins_genome * (sum_k F_k - M0_genome)`: the screen's genome floor deficit spread over all units
by bins, so the floors of a child sum to its genome floor. The screen's contig floors are F_k = M0_k - t bins_k /
bins_genome ([ps12](#ps12)), so a child's floor is M0_unit - t bins_unit / bins_genome up to rounding. This is an
imputed profile, not raw M1. Per-contig reports (evidence summary, painted junctions) are built from the pieces before
they are summed into units.

The M2 panel holds every retained eligible pair of a child below the per-child cap, so the full fit, the unit
omissions and the bootstrap fits all see the same complete set of two-parent configurations of retained parents; a
capped child's panel is incomplete in every fit and flagged. Resampling is conditional on full-data
preparations, source factors and schedules: later increments still depend on the filter states propagated through
an omitted unit. It measures conditional stability, not calibrated confidence or independent segregation.

LOBO aggregation is linear in the unit count: full additive totals minus one unit, distinct presence counts minus
that unit's flags, and graph-order moment totals minus its moments; the decisions equal per-unit refits. Each fit
still refits family and graph selection. Arrays cost H (units) times their eligible-edge/panel axes; each float64 H by
E array costs 8 H E bytes, plus N by N orientation statistics, shared inputs, score decode/stack buffers and worker
scratch. At N = 2,800 the decision task needs about 1.1 GB per unit (about 47 GB for a 42-Morgan genome) and the
score records about 0.19 GB per unit.

Parameters by name: `unit_morgans`, `tail_morgans`, `switch_clip`, `assessable_morgans`, `standard_morgans`.
Values and provenance are in the
[generated parameter reference](../reference/parameters.md).

Implementation: [science/pedigree/regimes.py](../../haplotype_reconstruction/science/pedigree/regimes.py),
[science/pedigree/blocks.py](../../haplotype_reconstruction/science/pedigree/blocks.py),
[science/pedigree/stacking.py](../../haplotype_reconstruction/science/pedigree/stacking.py),
[science/shared/material.py](../../haplotype_reconstruction/science/shared/material.py).

<a id="map-scale"></a>
## Map scale: the material regime under an estimated fallback rate

The cuts above are in true Morgans, but U is measured on the working map. Where the working map is the fallback rate
(`[genetic_map] rate_cm_per_mb`: contigs without a map file, and stretches beyond a map file's knots), the pedigree
checks that rate against a painting-based estimate before it chooses the regime. The estimate is the late of the
run's two rate estimates ([rl20](relatedness.md#rl20) is the early one): it never changes the working map of any
stage, only which regime's rule the pedigree applies.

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
- **Bias, stated honestly (review3 MUST-FIX 1).** On held-out simulations the adopted estimates read 0.85 to 1.08 of
  the generating rate. The bias depends on the rate: about -5 % at 5 to 8 cM/Mb, but approximately unbiased at
  2 cM/Mb, where seven genomes read 0.95 to 1.08 (mean +0.2 %; up to +8 %). Rerunning those seven genomes with a
  correct configured map (2 instead of 5 cM/Mb; same meioses) moved the estimate by -0.4 % on average (-3.2 % to
  +2.7 %): the high readings at 2 cM/Mb are the estimator's own, not a pull towards a too-long configured map. The
  simulations follow Haldane's model; under crossover interference the chain over-reads by about 2 to 5 % (an
  untested bias on real data, in the risky direction). The estimate is therefore not a conservative (low) reading at
  low rates, which is why it may only veto by default and is adopted only under test-agree.
- **Material units (two-pass Stage-1 unitization).** Stage 1 fits the preliminary recombination rate `er_p1` and misfit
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
- **Adopted** (may replace the working map's regime in adopt mode): not at a grid edge, at least `minimum_events`
  expected crossovers on the kept families (2 x frame span x r), 95 % half-width at most `maximum_half_width`, at
  least two families with frames, consistent. **Usable** (may veto): consistent, two families, not at a grid edge, at
  least `usable_minimum_events` expected crossovers and an interval whose lower end lies above the grid floor.

**Map files.** The estimate is fitted on the map-free contigs only: it must estimate the fallback rate, the quantity
it stands in for, and file contigs (another, varying rate) would contaminate it. Frames on map-file contigs, inside
the files' knots, give a diagnostic instead: the same chain on file-map coordinates estimates the ratio of the painted
crossover rate to the file map's, with a warning when its interval excludes 1. A genome fully covered by map files has
the same map under every mode, so the veto never acts there.

**Routes.** `[genetic_map] rate_estimate` (command line `--rate-estimate`):

| Mode | Route | Regime |
|---|---|---|
| `ignore` | working_map | the working map's alone; the estimate and its warnings are reported, nothing reads them (the forced configured map) |
| `veto` (default) | both_maps when the estimate is adopted or usable, else working_map | a call is released only when both maps' regimes release it |
| `adopt` | estimate when adopted and its interval excludes the working rate (test-agree, review3 MUST-FIX 2); both_maps when adopted with an interval covering the working rate, or usable; else working_map | the estimated map's regime alone on the estimate route |

The working rate is the working map's fallback rate: `rate_cm_per_mb`, or in adopt mode the early estimate when
[rl20](relatedness.md#rl20) adopted it. Both estimates are fitted on paintings made under that one working map.

**Material under the estimated map.** U is recomputed from the same prepared layouts: preparation records, for every
selector boundary, the part of its bin-centre interval measured by the fallback rate (all of it on a map-free contig,
the stretches beyond the knots otherwise; `PreparedComponent.selector_fallback_bp`), and each boundary's working
Morgans d becomes d + (r - r_working) 1e-8 x that length, its switch probability recomputed as preparation computes it.
The same is done at the interval's ends: when the cut-offs lie inside [U(lower end), U(upper end)] the run log, the
pedigree summary and the material statement carry a straddle warning, whatever the route (the decision uses the point
estimate).

**Which pedigree quantities read the estimated map.** Only the regime: U against the assessable and standard
cut-offs. The material units, the genome axis, unit weights, the D7 floors, the D8 orientation caps and the exclusion
weights keep the working map. The cut-offs are what the calibration fixed in true Morgans and what the map-scale
studies measured; moving the rest would need its own validation and a second scoring of every contig. In adopt mode
the early estimate already moves the whole working map when it is confident.

**Both maps: the explicit intersection.** When the two maps put U in different regimes, the lower regime's rule runs
the whole pedigree and the higher regime's rule runs to its released calls (no publication); a pedigree call is
released only when the higher regime releases the same call (observed-parent count and parents), and an edge only
when both release it. The intersection uses both fits because the regimes have different exposure and
informative-unit minimums. Withheld calls become unresolved with status `material_veto` (release
evidence `material_veto`);
edges released by both survive as marginal edges, as after the sibling guard; the views keep the parents before the
veto. A not-assessable lower regime gives the not-assessable product. The route can only withhold relative to the
working map's regime: it never releases a call that regime does not release. When the lower regime is the estimated
map's, its own rule usually withholds what the working map's regime alone would release (the veto pass then has
nothing left to withhold); the report therefore counts what the product withholds relative to the working map alone,
whichever rule withheld it, and the veto pass's share separately. On the estimate route (adopt) the working map's
regime also runs to its released calls, only to be counted (the product can then also add calls).

**Reports.** The run log prints the estimate, its route and its warning once, in every mode, then the material
statement: the regime under the working map alone and under the estimated map, the applied regime, and the released
calls and edges the product withholds (and adds) relative to the working map alone.
`pedigree/summary.json` carries `material` (U of each map, `working_regime`, `estimate_regime`, `applied_regime`,
`veto_regime`, the `withheld_*` and `added_*` counts relative to the working map alone, the veto pass's `vetoed_*`
share, straddled cut-offs and the statement; the counts are -1 when the product is not assessable but the working map
alone is, since its releases are then not computed) and, with `veto` and `adopt`, `map_scale` (the estimate, interval,
gate, route, family rows, file-map ratio and warning: record `pedigree/map_scale`; null with `ignore`, where nothing
in the pedigree reads the record).

**Evidence.** On 195 lab genomes the release code reproduces the rev-5 lab estimator's (contig, family) tables to
4e-12 nats and every rev-5 gate decision; the consistency test on material units (4.21) changes none of the release
gate's decisions on them. With the release gate (families x units, no contig rule): adopted estimates
read 0.85 to 1.08 of the generating rate on the development sets (46), held-out sets (23) and single- and
two-chromosome cells (15); none above 1.10; no interval's lower end above the generating rate. Usable-only estimates
(veto) read 0.70 to 1.33; every interval covered the generating rate. The intertwined-families case that rev 5's
contig rule guarded (three contigs, 30 expected crossovers, interval at the grid floor) is neither adopted nor usable.

Cost: frames, guard and fit in seconds to minutes on 8 cores (35 to 225 s on simulated genomes of 66 samples); memory
O(relevant samples x S^2 x B) for the emission caches of every component, and the target test's 25-symbol emissions.
The number of labels enters through the painting's S states. Frames cache fixed-width class matrices; the
foreign class, when carried, is one of their classes.
The builder reads the contig's complete selected-site sequence for the operators between frames. The graph reads paintings on
independent tasks and gathers frame tasks in contig, component and family order. Each target-removal decision
requires the previous round's genome-wide evidence. The rate fit parallelises independent sequence and rate cells.

Parameters by name: `mode`, `guard_nats`, `target_share`, `target_iterations`, `rate_grid`, `coarse_rate_grid_spec`,
`misfit_weights`, `pair_error_rates`, `target_entry_rates`, `target_exit_rates`, `error_run_starts`,
`error_run_ends`, `consistency_alpha`, `drop_margin`, `bootstrap_replicates`, `bootstrap_seed`,
`minimum_interval_units`, `minimum_events`, `maximum_half_width`, `usable_minimum_events`
(`PedigreeParameters.map_scale`). Values and provenance are in the [generated parameter
reference](../reference/parameters.md).

Implementation: [science/pedigree/map_scale.py](../../haplotype_reconstruction/science/pedigree/map_scale.py),
[science/pedigree/map_scale_frames.py](../../haplotype_reconstruction/science/pedigree/map_scale_frames.py),
[science/pedigree/map_scale_kernels.py](../../haplotype_reconstruction/science/pedigree/map_scale_kernels.py),
[science/pedigree/map_scale_chains.py](../../haplotype_reconstruction/science/pedigree/map_scale_chains.py),
[science/pedigree/map_scale_reads.py](../../haplotype_reconstruction/science/pedigree/map_scale_reads.py),
[science/pedigree/material_veto.py](../../haplotype_reconstruction/science/pedigree/material_veto.py),
[science/pedigree/regimes.py](../../haplotype_reconstruction/science/pedigree/regimes.py),
[stages/pedigree/map_scale.py](../../haplotype_reconstruction/stages/pedigree/map_scale.py).

<a id="ps01"></a>
## ps01 Scoring-side candidate universe, dyad sets and evidence-free candidates

Treat every sample as a target and every other sample as a candidate parent. Availability is component-specific: it requires an observed painting site whose likelihood spread exceeds the named threshold. An unavailable parent reduces M1 to M0, or M2 to the other parent’s raw M1; its exposure is zero. Availability, information-exponent counts and excursion support have different informative tests and must remain separate.

Implementation: [stages/pedigree/prepare.py](../../haplotype_reconstruction/stages/pedigree/prepare.py), [science/pedigree/prepare.py](../../haplotype_reconstruction/science/pedigree/prepare.py), [science/pedigree/block_scoring.py](../../haplotype_reconstruction/science/pedigree/block_scoring.py).

Parameters by name: `INFORMATIVE_GL_SPREAD`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps02"></a>
## ps02 Marker selection and component admission

Select markers within half-open painting bins, keeping all in a small bin or evenly spaced truncated-index positions otherwise. Require every painted position to exist in evidence. Admit a component when selected likelihood triples are nonuniform, without substituting the observation mask for that test. Preserve painting component order and gaps in component indices. Anchoring is determined before subsampling; background and unanchored track statuses become unknown classes.

Implementation: [science/pedigree/prepare.py](../../haplotype_reconstruction/science/pedigree/prepare.py).

Parameters by name: `markers_per_bin`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(L); O(N M). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps03"></a>
## ps03 One likelihood per configuration

Every observed selected marker of a child enters each configuration's forward chain once, at full strength (4.22 R4 1a): there is no tempered view, information exponent, information group or pooled average of two views, and no transferred working temperature from the painting's confidence divisor. The dependence of markers covered by the same reads stays inside the model through the child's read state ([child read state](#child-read-state)); the parents' source chains keep the painting's path strength ([ps05](#ps05)), a declared design that keeps full sibs apart from parents.

Implementation: [science/pedigree/read_forward.py](../../haplotype_reconstruction/science/pedigree/read_forward.py), [science/pedigree/prepare.py](../../haplotype_reconstruction/science/pedigree/prepare.py).

Parameters by name: none (the information-block, effective-marker and transferred-temperature settings are removed).

Cost and scope: one forward chain per configuration, O((M_obs + B)·S²).

<a id="ps04"></a>
## ps04 Selector switch probabilities and configured material

Use the run map's interval distance, including fallback tails, for Haldane selector-switch probabilities and apply the selector floor. The shared Haldane helper supplies the expm1 form. The selector probabilities, clipped below one half, also give each component's working-map material ([material units](#material-units)). Each contig additionally records its configured material, m(L) - m(0) of the run map (the map and its fallback-rate tails) with L its last evidence position: the contig's fixed weight in the exclusion e-value ([PS20](#ps20)).


Implementation: [science/pedigree/prepare.py](../../haplotype_reconstruction/science/pedigree/prepare.py).

Parameters by name: `SELECTOR_SWITCH_FLOOR`, `switch_clip`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(B). These terms describe the unit's work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps05"></a>
## ps05 Source chain with the painting's read state

Every sample as a candidate parent is an HMM over (ordered diplotype u, read class c), S² C states, read at the painting's path strength on its reference grid. From (u, c) at bin b to (v, c') at bin b + 1 the weight is A_b(u, v) E_{b+1}(v)[c, c'], E_b(v)[c, c'] = exp(e_b(v) + l_b(v)) M_b(v)[c, c']: A_b the painting's label-level copying transition (each track resets with the painting's reset probability onto a label drawn from the destination law, BACKGROUND at the unexplained copy's mass), e_b the tempered scalar bin emission, M_b the bin's read matrix and l_b its log scale (the class at the previous bin's last selected site carried through the bin's sites to the class at its last site; the first bin starts from the first site's class law). An ordered v with v1 > v2 reads the unordered pair's matrix with both class indices permuted by J (the homologue swap of the classes), so the chain is invariant under (a, b, c) ↔ (b, a, J c). Without read state (`read_classes` = 1, or a sample deep at every site) C = 1 and M = 1: the scalar chain, through the same kernels. The first bin's diplotype prior is that process's stationary law, the destination law on each homologue; the painting's panel-error state is left out.

The read matrix tempers each site's per-class read factor with the bin's weight w, f_l(c) = R_l(c)^w.
The untempered factors average to one over the site's class law, Σ_c π_l(c) R_l(c) = 1. By Jensen's inequality the
tempered average is strictly below one when 0 < w < 1 and R_l varies among classes with positive probability under
π_l. This deficit arises at heterozygous allele configurations, which can also occur for a repeated BACKGROUND
label. Over a bin the class-path average of the tempered product is at most the untempered bin likelihood to the
power w. The source chain uses the bin-level correction (4.22 D5) to remove this deficit.

Each pair's bin matrix keeps its tempered shape (its class dynamics), and its log scale becomes
l_b(v) = w log(α_b M_b^1(v) 1) − log(α_b M̂_b(v) 1), with M_b^1 the untempered bin matrix including its scale and
M̂_b the stored, rescaled tempered matrix. Thus α_b exp(l_b) M̂_b 1 = (α_b M_b^1 1)^w. The total from the entering
class law α_b is the bin's untempered read likelihood to the power w, the same exponent used for the scalar
emission. A second pass over (sample, label pair) starts with the first bin's entry site class law and normalises
α_{b−1} M̂_{b−1}(v) to get α_b. This approximates the source predictor by carrying the class law along the fixed
label pair, omitting label transitions and scalar emissions from the carry. Each pair carries its own α even
when pairs share a bin's matrix. In exact arithmetic the correction multiplier is at least one and equals one
at w = 1, where rounding contributes about 10⁻⁸ nats. The correction makes a bin without read sharing exactly
neutral.

Without the correction, short paired-end reads at low per-sample depth, whose read evidence is weak, lost their
true parents to the penalty. Zero_stress kept 41 of 68 released edges (68 with the correction or without the read
state) and bc8 at 2.5x released none (120 with the correction). Long reads kept their read-state gains, which the
scalar source chain loses entirely (famhs 0 of 98). The painting, its calibration, family phase and the map-scale
frames take the same correction (4.22 D5P, [painting](painting.md), read-state tempering).

Exact forward-backward per sample: backward class vectors β_b(u, c) (one reset contraction per class, O(S²), max-normalised per bin), then the transmission-oriented propagation over (x, y, c), x the transmitted homologue's label: P_{b+1}(x, y, c') = (1 − τ_b) D(x, y, c') + τ_b D(y, x, J c'), D(v, c') = Σ_{u, c} P_b(u, c) A_b(u, v) E_{b+1}(v)[c, c'] β_{b+1}(v, c') / β_b(u, c), from the homologue-symmetrised first-bin posterior, τ_b the meiotic switch probability ([PS04](#ps04)). Its class-free law is the homologue-symmetrised marginal at every bin (the selector is stationary at one half and independent of the parent's data); the transmitted marginal π and the three flows of the transmitted coordinate (same state, leaving, entering) are the class-summed scalar formulas with each class's right weights r_b(v, c) = Σ_{c'} E_{b+1}(v)[c, c'] β_{b+1}(v, c'), and are normalised with the propagated law. Preparation computes and stores, class-free: the unordered pair masses (exposure), π, the flows and BACKGROUND's transmitted ALT probability ([PS06](#ps06)); no class axis is stored. Evidence-free samples keep the prior chain (no emission, no read state), stationary at the destination law. Available samples losing supported mass raise an invariant error naming the original sample, the component and the boundary. One bounded, contiguous evidence slice supplies the painting builder at a time. A bypassed sample occupies only class zero and its source and map likelihoods reduce to the scalar model.

The read axis contains the fixed-width own classes and one foreign class
([painting](painting.md#foreign-read-class)). At component entry the own probability is exp(−m), where m is twice
the product of the foreign share and the sample's covering depth per homologue; the foreign class has the rest.
A library that QC A corrected has m = 0 because its likelihood models its foreign reads, and the
GL-anchored donor ratios would count them twice.
The source chain, the child's read law and the map-scale frames read the same m. At a
selected site with read survival phi, the foreign read persists with probability phi and arrivals follow the
Poisson absence probability exp(−m(1−phi)). The foreign read's allele follows the cohort frequency at every site.
The own and foreign
classes carry through every bin boundary and each
copying move. D5 uses the separate fixed-pair carry to set the bin correction, which enters the joint source
likelihood once. At zero share the law and operators reduce to the own class model.

Implementation: [stages/pedigree/prepare.py](../../haplotype_reconstruction/stages/pedigree/prepare.py), [science/pedigree/read_sources.py](../../haplotype_reconstruction/science/pedigree/read_sources.py), [science/pedigree/sources.py](../../haplotype_reconstruction/science/pedigree/sources.py), [science/pedigree/prepare.py](../../haplotype_reconstruction/science/pedigree/prepare.py).

Parameters by name: `emission_log_floor`, `read_classes`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: For S labels, C own classes and L selected sites, source smoothing costs O(L S² (C² + S)) per sample.
The backward checkpoint has O(B S² (C + S)) entries. Stored source laws have no read axis.

<a id="ps06"></a>
## ps06 Transmitted-state projection: prepared laws and transmitted ALT

The projection reads the prepared transmitted marginal and flows ([PS05](#ps05)), mixes in the painting-failure process, and builds the bridges ([PS07](#ps07)) from the mixed laws.

**Unexplained stretches in the transmitted law.** A stretch of a child's homologue that is not a copy of its parent (a sample-specific stretch, or one that either painting has wrong) would otherwise be charged site by site in M1 and M2, against an M0 whose null slot can draw it from the population at no such cost. Two independent stationary processes say how such a stretch arises, and the transmitted state is an unexplained copy (BACKGROUND with the cohort law) while either is on: the run's shared painting-failure process F ([the unexplained copy](observation.md#ux01): entry `failure_region_rate` per Morgan of the working map, mean length `failure_region_length` Morgans, on the selector's Haldane distances; the relationship model's [PD28](#pd28) and the family phase's), and the painting's own estimated panel-error chain of the component (share and per-bp rate, [painting pr06](painting.md#pr06)), the state the source chains leave out. With the indicator's edge joint (off-off k, off-on e, on-off l, on-on u; share p = e + u) the mixed law and its flows are exact: π′(s) = (1 − p) π(s) + p [s = BACKGROUND]; the diagonal flow k d(s), plus u + e π_b(BG) + l π_{b+1}(BG) for BACKGROUND; the outgoing flow k o(s) + e π_b(s), and k o(BG) + l (1 − π_{b+1}(BG)) for BACKGROUND; the incoming flow k i(s) + l π_{b+1}(s), and k i(BG) + e (1 − π_b(BG)) for BACKGROUND. BACKGROUND's transmitted ALT at a marker is the posterior mixture ((1 − p) π_b(BG) q + p q_cohort) / π′_b(BG). Every consumer (the null frequencies, the screen's bounds, M1, M2, the relative proxies, the exclusion) reads the mixed projection; no state is added and the cost is O(N B S).

The within-bin conditional uses the same incoming class message, site factors and exit suffix as the source.
It averages the untempered configuration conditional under the tempered class posterior, including the foreign
class. A missing marker or zero BACKGROUND marginal keeps the panel frequency.

**Parent painting-failure chain (`PRESERVE_BG`).** Alongside the unexplained-stretch mixture, `parent_failure_chain` constructs a per-candidate 2-state Markov chain `z ∈ {0: parent bridge, 1: detached null}` as the exact subdivision-invariant, time-reversible Markov projection of `Z_k = F_k ∨ B_k` for two independent indicator chains on the Haldane distances `d_k = -0.5 log(1 - 2 τ_k)` of `selector_switch_probability` (`τ_k = 0.5` yields `d_k = ∞`, `m_x = 1`):

- `F_k`: the stationary continuous-time painting-failure process (`failure_region_rate` λ per Morgan, `failure_region_length` l Morgans), with stationary share `p_f = λ / (λ + 1/l)`, edge mixing `m_x = 1 - exp(-(λ + 1/l) d_k)`, and base entry `p01_base = p_f m_x` (exit `(1 - p_f) m_x`).
- `B_k ~ Bern(q_k)`: driven by each candidate `p`'s raw (pre-mixture) `BACKGROUND` posterior `g_k = raw_background[p, k] ∈ [0, 1]` via `q_k = g_k / (1 + g_k) ∈ [0, 1/2]`, mixing the maximally coupled zero-distance transition (weight `1 - m_x`) with an independent draw `Bern(q_{k+1})` (weight `m_x`):
  - `q_enter_0 = max(0, q_{k+1} - q_k) / (1 - q_k)`, `q_exit_0 = max(0, q_k - q_{k+1}) / q_k` (`0` when `q_k = 0`),
  - `q_enter_eff = m_x q_{k+1} + (1 - m_x) q_enter_0`, `q_exit_eff = m_x (1 - q_{k+1}) + (1 - m_x) q_exit_0`.

The projected chain `Z_k = F_k ∨ B_k` preserves exact marginals `P(Z_k = 1) = p_f + (1 - p_f) q_k` at every bin:

- bin 0: `failure_init = P(Z_0 = 1) = p_f + (1 - p_f) q_0`,
- edge `k -> k + 1`: `failure_enter = p01 = p01_base + (1 - p01_base) q_enter_eff`, and `failure_exit = p10 = (1 - p_f) (p01_base (1 - q_k) (1 - q_enter_eff) + q_k q_exit_eff) / P(Z_k = 1)`, taking the continuous limit `m_x (1 - q_{k+1})` when `P(Z_k = 1) = 0`.

The chain is strictly stochastic (probabilities in `[0, 1]`), subdivision-invariant, time-reversible under chromosome mirror, threshold-free, REF/ALT swap equivariant, and introduces no extra tunable parameters.

Implementation: [science/pedigree/read_sources.py](../../haplotype_reconstruction/science/pedigree/read_sources.py), [science/pedigree/projection.py](../../haplotype_reconstruction/science/pedigree/projection.py).

Parameters come from painting calibration, including the common epsilon; the failure process reads `failure_region_rate` and `failure_region_length` ([PD28](#pd28)).

Cost and scope: O(N L S (C² + S)) for the read-conditioned BACKGROUND ALT (L the painting's selected sites; O(N M S) without read state), in preparation; the projection itself O(N B S) plus the bridges.

<a id="ps07"></a>
## ps07 Maximum-entropy bridges

Validate and clip rounding-sized negative residual flows; a zero residual uses the diagonal branch and skips later checks. Normalise both flow vectors by the row total, validate Hall loads, and choose the Hall state by load, marginal mass and explicit index convention. Use the star branch at the Hall boundary, otherwise bracket the all-small or one-large root. Bisect to the named cap or adjacent endpoints, preferring the lower endpoint on equal residual. On the all-small branch the state that sets the bracket end q_max (ties as in the large-branch search) has a square-root fold there: when its discriminant factor 1 − qL is at most the square root of machine epsilon, its diagonal product u is taken from the root equation q(1 + Σu) = 1 instead of its own quadratic root, which a root within rounding of q_max would move by about the square root of machine epsilon. Choose the pivot, construct arms, then check nonnegativity and reproduced marginals. The bridge tolerance is a post-check tolerance, not a root tolerance; failure has no fallback.

Implementation: [science/pedigree/projection.py](../../haplotype_reconstruction/science/pedigree/projection.py).

Parameters by name: `bridge_max_iterations`, `HALL_ULPS`, `HUB_MASS_TIE`, `release`, `tolerance`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N B (S² + iterations S)); iterations is capped by the named bridge bisection limit.

<a id="ps08"></a>
## ps08 Source-gap excursion mixture

Compute excursion strength from the smaller adjacent-bin informative-marker count and the support target; a nonpositive support setting disables it. Apply the excursion after each bridge only when its strength is positive. Mix the bridged values with a uniform share calculated from the pre-bridge input mass along that axis. The mixture represents uncertain source identity through evidence gaps.

Implementation: [science/pedigree/projection.py](../../haplotype_reconstruction/science/pedigree/projection.py), [science/pedigree/forward.py](../../haplotype_reconstruction/science/pedigree/forward.py).

Parameters by name: `source_gap_support_sites`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N M); O(S²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps09"></a>
## ps09 Null source of an unobserved parent slot

Build a child-specific null frequency by subtracting its available contribution from the total candidate mass, clipping rounding residues and adding the positive symmetric prior. Derive diagonal/off-diagonal transition coefficients from the source transition and selector probability. A genuinely negative persistence raises; a rounding-sized negative persistence saturates to the uniform kernel. Execute the declared coefficient form in axis order. The null slot is unobserved parentage, not a named individual.

Implementation: [science/pedigree/forward.py](../../haplotype_reconstruction/science/pedigree/forward.py).

Parameters by name: `null_prior_samples`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N B S). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps10"></a>
## ps10 Child emission and forward likelihood of M0, M1 and M2

Initialise M0, M1 and M2 from null or observed-parent source laws. Each candidate-parent slot carries its 2-state painting-failure coordinate `z ∈ {0: parent bridge, 1: detached null}` ([ps06](#ps06)), giving 1 layer for M0, 2 layers for M1, and 4 factorised layers `(z_1, z_2) ∈ {0, 1}²` (indexed `2 z_1 + z_2`) for M2 where the two parent slots evolve independently. At bin 0, each candidate slot `p` starts at `(1 - failure_init) π[p, 0]` on `z = 0` and `failure_init · null_frequency[child, 0]` on `z = 1`. At each bin boundary, update the first slot then the second (`advance_parent_slot` for each observed-parent slot, `apply_null` for each unobserved slot):

- *Attached stay (`z: 0 → 0`, weight `1 - p01`):* advance through the candidate's maximum-entropy bridge before the gap excursion.
- *State-preserving detachment (`z: 0 → 1`, weight `p01`) and detached stay (`z: 1 → 1`, weight `1 - p10`):* both evolve under the child's null kernel `apply_null`, sharing one linear `apply_null` pass on `(1 - p10) detached + p01 active`.
- *State-preserving re-attachment (`z: 1 → 0`, weight `p10`):* apply the row-stochastic kernel `R_{p, k+1}(a' | a) = π[p, k+1, a] 1_{a' = a} + (1 - π[p, k+1, a]) π[p, k+1, a']`, preserving founder state `a` with probability `π[p, k+1, a]` and otherwise redrawing from `π[p, k+1]`.

While attached (`z = 0`), a candidate slot emits through `candidate_alt[p]`; while detached (`z = 1`), it emits identically to M0 through the unconditioned cohort `state_alt` law, so a parent painting failure detaches to a symmetric M0-matched null track rather than paying site-by-site mismatches. Because `candidate_alt[p, site, a] == state_alt[a, site]` for every named state `a < S - 1`, cached called-founder emission products and read-class transfer tables are shared across all `z` layers. Multiply observed-marker emissions in site order; recompute a whole unstable bin in log space. Each bin's emissions are divided by their largest value before they multiply the forward state, and the normaliser enters the log likelihood. The score is the configuration's one forward log likelihood ([ps03](#ps03)). With the painting's read state the chains also carry the child's read class ([child read state](#child-read-state)).

Implementation: [science/pedigree/forward.py](../../haplotype_reconstruction/science/pedigree/forward.py), [science/pedigree/read_forward.py](../../haplotype_reconstruction/science/pedigree/read_forward.py), [science/pedigree/read_block_forward.py](../../haplotype_reconstruction/science/pedigree/read_block_forward.py), [science/pedigree/read_m2.py](../../haplotype_reconstruction/science/pedigree/read_m2.py), [science/pedigree/selective_m1.py](../../haplotype_reconstruction/science/pedigree/selective_m1.py).

Parameters by name: `mismatch_probability`, `COMMON_EMISSION_CACHE_BYTES`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O((M_obs + B)·S²); O(S); O(N (M + B) S²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="child-read-state"></a>
## Child read state in the configuration chains

The child carries its own read class in M0, M1, M2 and the relative models. The transmitted founder pair moves
at bin boundaries through the source bridges and excursion. Each read class has the same founder movement.
The read law starts at the first chosen marker. A gap composes the selected-site transitions up to the next
observed marker, including unobserved selected sites. Own-origin classes have a small square block. The gap's
foreign part stores the arrivals from each own class, the row of the foreign class and its persistence term.
Each distinct entry is rounded once to float32 for storage.

At every observed marker the likelihood for the transmitted pair is the mixed genotype likelihood times the read
factor. Two copies of a named founder share one physical allele, including at an unresolved marker. Distinct
named founders and each BACKGROUND copy draw independently. The read factor averages the four ordered configuration
ratios with weights proportional to the probability of the allele configuration and its mixed genotype likelihood. Each own ratio uses the
own count likelihood divided by its mean under the own law. Each foreign ratio uses the same GL-anchored donor
count law as the source. The child applies its observed-marker factor once at full strength. D5 tempering is confined to the source and target-frame operators. A bypassed child
stores no slots and reduces to the scalar likelihood.

When the stored transition into the child's next observed marker has identical rows, its destination law is
independent of the incoming class. For each founder pair, summing the incoming class mass before that transition
gives the same forward likelihood. The recursion can propagate a single value per founder pair across preceding
bin edges, including empty bins, up to that marker. Its class law is restored from the common row for the
marker emission. At the end of the observations only total mass is needed. Tests use exact row equality on the
stored operator. An arbitrarily small difference between rows keeps the full class dimension. The relative proxies
apply the same rule within each inheritance layer.
The M1 certificate with read state is the exact M1 likelihood of every eligible pair in the child batch.
The screen's queries read those same scores.

Implementation: [science/pedigree/child_reads.py](../../haplotype_reconstruction/science/pedigree/child_reads.py), [science/pedigree/read_forward.py](../../haplotype_reconstruction/science/pedigree/read_forward.py), [science/pedigree/read_gaps.py](../../haplotype_reconstruction/science/pedigree/read_gaps.py), [science/pedigree/relatives.py](../../haplotype_reconstruction/science/pedigree/relatives.py), [science/pedigree/prepare.py](../../haplotype_reconstruction/science/pedigree/prepare.py).

Parameters by name: `read_classes`, `class_transfer_cache_bytes`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

For J observed slots, S labels, C own classes and B bins, one configuration costs
O(J S² (C² + S) + B S² (C + S)). The gap and ratio storage per child is O(J (C² + S)) and the live
state is O(S² (C + S)). The fixed-width own-block cache reuses transfer products over identical panel words.

<a id="ps11"></a>
## ps11 Block-certificate upper bound on chromosome M1

Bound the 2-state `PRESERVE_BG` M1 HMM over each block using a sound `2S × S` backward envelope (`certificates.block_upper`). `certificates.global_common_logs` constructs two emission-bound layers per child and bin (`[n, B, 2, S, S]`): layer `0` (`z = 0`) keeps called named alleles exact and relaxes uncertain parental alleles (including candidate-specific `BACKGROUND`) to `[0, 1]` endpoint likelihoods, whereas layer `1` (`z = 1`) uses the exact unconditioned `state_alt` emission matching M0. Group available candidates by painted words in two aligned block partitions (`selective_bounds.Geometry`), choosing a content-hash reference member per group and recording outward-padded group envelopes for bridge TV distance and row mass, destination re-attachment marginals (`pi_lo`, `pi_hi`, `pi_tv`, `pi_mass`, `pi_ref_mass`), and parent-failure transition intervals `[p01_min, p01_max]` and `[p10_min, p10_max]`. At each boundary in the backward pass, slot 2 advances via the exact child null kernel on both layers; on slot 1, `z = 1` stays via the exact null kernel (`null1`) and re-attaches via the groupwise endpoint upper bound on `R_{p, b}`, `z = 0` stays via the reference bridge plus TV/mass envelope (`b0_hat`) and detaches via exact `null1`, and the linear mixtures in `p01` and `p10` take their exact interval-endpoint maxima. Take the minimum partition bound and sum components outward; unavailable candidates get exact M0. Bounds choose which exact cells are queried, but never replace a retained exact score. Validity must hold for unqueried cells too. With the read state the certificate of a pair is its exact M1: every eligible pair is scored once per child batch and the queries read those scores ([child read state](#child-read-state)).

Implementation: [stages/pedigree/screen.py](../../haplotype_reconstruction/stages/pedigree/screen.py), [science/pedigree/selective_bounds.py](../../haplotype_reconstruction/science/pedigree/selective_bounds.py), [science/pedigree/certificates.py](../../haplotype_reconstruction/science/pedigree/certificates.py).

Parameters by name: `selective_upper_ulps`, `selective_upper_state_factor`, `selective_bound_ulps`, `certificate_gl_ulps`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(batch B S² m); O(batch·G·B·S²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps12"></a>
## ps12 Certified M1 search, genome retention and the floor profile (CompactM1)

Query the complete maximal-bound tie class first, then exhaust the best frontier and floor frontier in that order. Compute retention with the dimension-fixed contiguous chromosome reduction before completing every local maximum. Apply the resulting floor profile exactly once to nonretained eligible identities. Every query verifies finite exact scores below their bounds; every unknown local cell must lie strictly below the completed local maximum. Batch width and cache lifecycle cannot change retention or the floor.

**Retention level (4.25).** The screen anchors each child at its own null donor: the M0 configuration it already scores, both slots drawn from the leave-child-out cohort source ([ps09](#ps09)). With l_j = M1_j(c | x) - M0_j(c) the contig terms of candidate x, x keeps its raw chromosome M1 for child c when its leave-one-contig-out score sum_j l_j - min(0, min_j l_j) is at least -t (`null_anchored_retention_nats`): the genome evidence against the null donor with the candidate's most adverse contig term left out. The comparison uses exact raw scores (correctly rounded totals) and keeps ties at the cutoff. The cutoff is fixed before any query and reads neither the child's best candidate nor marker counts. The score is nondecreasing in every contig term, so the floor frontier queries every identity whose certificates' score reaches the cutoff, and no unqueried identity can be retained. The best exact total and the chromosome maxima are still certified and recorded.

Every other eligible identity takes the floor profile F_j = M0_j - t bins_j / bins_genome, where bins_j counts the painting bins of the contig's scored components. Its genome sum is the cutoff, and its split over contigs is the one the stacking computes ([material units](#material-units)). The decision's floored rows and the diagnostic utilities ([ps13](#ps13)) therefore read the same profile. A floor component is a stored substitute for a screened-out identity, not an upper bound on that identity's chromosome score: it can sit on either side of the raw score it replaces.

A child with no candidate at or above its cutoff retains nobody. Its M2 panel is empty, and every eligible identity enters the decision as one floored row. A child with no eligible parent keeps the -inf sentinels and has no rows.

*Why leave one contig out.* The decision's bootstrap and leave-one-unit-out fits omit or down-weight regions. A candidate that the full data excludes through a single region, such as a sib's IBD0 contig, competes in those fits and keeps the identity unresolved. A floored row cannot stand in for it. In the paired decision replays of the 4.25 item 6 design, a plain genome level (L >= -60 or -150) released false edges on the parent-free f3 design that 4.24 does not. At 60 nats the leave-one-contig-out level preserved all released edges across the 23 rel5 simulations and real TroMau. At 150 nats the true cs_tl parent stayed in the screen, but its bootstrap identity support fell from 1.000 to 0.931 and the release rule withheld the identity. A contig holds one or more 1-Morgan units, so the contig form approximates the leave-one-unit-out fits. Bootstrap fits that drop several units at once are not covered in principle.

What the level does and does not guarantee:
- *A conditional bound.* If the M1 and M0 contig terms were conditional factorizations of normalized joint laws of the child's observations, and M1 were the true law, Markov's inequality would give P(L <= -t) <= e^-t whatever the markers, Morgans, founders or depth. The working scores are not calibrated joint laws. Paintings, founder panels and read parameters are fitted on data that include the child, and the null also fills M1's missing slot. The score is therefore an empirical screening score, and the level is set on simulation truth.
- *Numerical weight in the full-data fit.* An excluded identity's raw L is at most its leave-one-contig-out score, so below -t. The excluded identities' raw full-data likelihood ratios against M0 therefore total at most (N - 1) e^-t, below double-precision machine epsilon for any realistic N.
- *What the guarantee does not cover.* The exposure gate still applies to a floored row. A resampled fit weights the floor by the bins it keeps. An excluded identity's pairs are absent from M2 even where a known mate would raise them. Decision effects are measured by replays, not proven.

The default level is 60 nats. It excludes one true foreign-read stress dyad from the screen (-60.4 nats without its worst contig). The 4.24 decision already withheld that edge. Panels shrink or stay the same on the replayed designs with sequenced parents. On real TroMau the mean retained count falls from 2.09 to 1.10 per child. On parent-free f3, leaving a contig out retains sibs that one IBD0 contig excludes. The panel grows by a factor of 2.2 and the pair cap ([ps15](#ps15)) binds for 94 children, up from 28 in 4.24.

From 4.20 to 4.24 the screen kept candidates within 60 T nats of the child's *best* candidate (T = sqrt(ceil(selected markers / 100)), the 4.20 band that 4.24 restored after the R6 replays). The best candidate of a child is usually another parent-offspring relative, so that width followed the information gap between relatives rather than relatedness to the child. It also grew with marker density at a fixed map length.

Implementation: [science/pedigree/selective_screen.py](../../haplotype_reconstruction/science/pedigree/selective_screen.py), [science/pedigree/selective_m1.py](../../haplotype_reconstruction/science/pedigree/selective_m1.py), [science/pedigree/m1.py](../../haplotype_reconstruction/science/pedigree/m1.py).

Parameters by name: `null_anchored_retention_nats`, `selective_sum_ulps`, `selective_frontier_ulps`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(C·batch·N); O(C ΣR). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps13"></a>
## ps13 Robust screen utilities and search diagnostics

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Compute robust diagnostic utility from tied-rank evidence and a centred softmax of floored chromosome scores with contamination and chromosome weights. The softmax is each chromosome's posterior over the identities at full strength (temperature 1, as every configuration likelihood: [ps03](#ps03)); 4.25 retired the 4.20 band's temperature with the band. The softmax is not clipped at the score floor. A child that retains nobody has one common floored score per chromosome, so its utilities tie. Rank utilities only to describe the already bounded panel, after count release and before the guard. A panel is not a utility prefix, and these utilities decide no call.

Implementation: [science/pedigree/panel.py](../../haplotype_reconstruction/science/pedigree/panel.py).

Parameters by name: `rank_weight`, `chromosome_contamination`, `maximum_contig_weight_ratio`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(C Σ_c n_c); O(C N²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps14"></a>
## ps14 Exact full-data ranking for capped children

Count the eligible canonical pairs of each child's retained parents. A child with more pairs than the cap
receives one full-data M2 score for each eligible pair. The score uses all observed markers, with each parent's
candidate-specific BACKGROUND probabilities and the child's full-strength read likelihood. If a component lacks
one candidate it contributes the observed candidate's M1 score. If it lacks both it contributes M0. Sum components
within each contig and round the contig score once upward to float32. The genome ranking adds these keys in
configured contig order in float64. Full-data scoring applies at every configured foreign share.

Named founder alleles are shared by all candidate parents. The scalar bin-emission products and, for bounded
read widths, the products of the read-class operators for unchanged state pairs can therefore be reused across
a child's configurations. A candidate BACKGROUND state keeps its own emissions. Read-class transfer storage is
bounded per worker. The block scorer also reuses the component score
of each distinct configuration when unavailable parental slots map multiple rows to the same M1 or M0 chain.

Implementation: [science/pedigree/pair_bound_screen.py](../../haplotype_reconstruction/science/pedigree/pair_bound_screen.py)
and [science/pedigree/read_score.py](../../haplotype_reconstruction/science/pedigree/read_score.py).

Parameters by name: `max_pairs_per_child`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: The cost per eligible pair of a capped child is one ordinary likelihood pass over its components.

<a id="ps15"></a>
## ps15 M2 panel admission

Admit every eligible pair of a child's retained parents (canonical parent ordering); there is no relevance screen. A screen proves exclusion only for the fits it screens, while the decision reuses the panel in every bootstrap and leave-one-unit-out fit: a pair rejected on the full data (or on any fixed family of fits) can be the best configuration of a resampled fit, and its missing row then lowers the two-parent evidence there. Below the cap the M2 evidence is therefore exact over the retained parents in every fit. A per-child pair cap (`max_pairs_per_child`) bounds the panel at cap x N rows. A child with more pairs keeps those with the largest full-data M2 keys, including all ties at the cap and every indeterminate key. It is flagged (`capped_children`, `M2PanelCapped`): its M2 evidence then covers an incomplete panel, a lower bound, and the cap can discard a competitive pair. Children retain many parents, and so reach the cap, at low depth and in large sib-rich cohorts.

Implementation: [stages/pedigree/screen.py](../../haplotype_reconstruction/stages/pedigree/screen.py), [science/pedigree/panel.py](../../haplotype_reconstruction/science/pedigree/panel.py).

Parameters by name: `max_pairs_per_child`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(C P); O(C P). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps16"></a>
## ps16 Panel M2 scoring, fallback rows and the piece record

For each component, obtain pair masses before projection, score M0, score unique fallback dyads for pairs with exactly one available parent, then score M2 where both are available. Use raw fallback M1 or M0 for unavailable slots. Credit every bin's increment to its piece of the genome's material units ([material units](#material-units)); each contig publishes its pieces, its genome offset and the screen's floor of each child. The stacking sums pieces into units and spreads the genome floor deficit; the one-parent profile is floored there exactly once.

Implementation: [stages/pedigree/scores.py](../../haplotype_reconstruction/stages/pedigree/scores.py), [science/pedigree/block_scoring.py](../../haplotype_reconstruction/science/pedigree/block_scoring.py), [science/pedigree/stacking.py](../../haplotype_reconstruction/science/pedigree/stacking.py).

Parameters: supplied typed inputs and the stage's [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(T (M + B) S²). These terms describe the unit's work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps17"></a>
## ps17 Posterior-expected exposure (Morgan-weighted nominal bins)

Compute anchored shared/explained and fully anchored nonmatching pair probabilities, clipping rounding residues. Each unordered edge is evaluated with its lower sample index in the child role and then mirrored. Weight every component bin by its trapezoidal Morgan exposure weight (`bin_morgan_weights`): endpoint bins take half their single adjacent edge Haldane distance (`0.5 * d[0]` and `0.5 * d[-1]`) from `selector_switch_probability` and interior bins take `0.5 * (d[b - 1] + d[b])` (edges at or below `SELECTOR_SWITCH_FLOOR` contribute `0.0` Morgans), divided by `ExposureParameters.nominal_bin_morgans` (`0.002` M = `0.20` cM, matching `reference_window_morgans`). For every component with `B >= 2`, the weights conserve total genetic length `L / nominal_morgans` exactly under bin refinement, so $\Delta M = 0$ coldspot bins carry zero weight while `0.20` cM reference windows carry weight `1.0`. The uniform unit-weight fallback (`1.0` per bin) is decided at genome scope from unfloored component exposure (`genome_has_positive_exposure`): it applies only when every informative component across the genome has zero unfloored genetic span, so a zero-span scaffold in a mixed genome contributes zero exposure weight rather than taking share from recombining chromosomes. Accumulate Morgan-weighted `edge_matched`, `edge_exposed`, `pair_explained`, `pair_exposed`, `callable_bins`, and `total_bins` over the bins of each piece so exposure adds over pieces into units with exact chromosome-mirror symmetry. Evidence-free members contribute zero; diagonal matched/exposed values are retained. Exposure is posterior expectation, not an observed meiosis count.

Implementation: [science/pedigree/exposure.py](../../haplotype_reconstruction/science/pedigree/exposure.py), [science/pedigree/block_scoring.py](../../haplotype_reconstruction/science/pedigree/block_scoring.py).

Parameters by name: `nominal_bin_morgans`, `report_edge_coverage`, `report_pair_explainability`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O((E/2 + T)·B·S(S+1)/2); O((E + T) B S²/2). These terms describe the unit's work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps18"></a>
## ps18 Minimum painted junction counts and callable bins

Pool locally identical selected-marker allele trajectories by first occurrence and run the exact minimum-switch dynamic programme over unordered trajectory pairs. Unknown labels permit every compatible trajectory. Return the minimum final change count and count nonnegative labels on both tracks as callable bins. The parsimonious count does not identify a unique event placement.

Implementation: [science/pedigree/junctions.py](../../haplotype_reconstruction/science/pedigree/junctions.py).

Parameters by name: `junction_unreachable_state`, `junction_unreachable_count`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N B J²); O(J²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ps19"></a>
## ps19 Minimum-switch schedules and joint transmission likelihood

Order selected-marker trajectories in the contig's canonical REF/ALT coding and pool locally identical classes.
Trace each sample's minimum-switch unordered trajectory pair per bin through its released painted classes, taking the
first minimum path in pair order or the last under the explicit reversal convention. Alternative equally parsimonious
whole paths are not integrated. Build the schedule, its local homologue classes, the mask of bins with both released
labels known (the bins that emit, with the label posterior's errors below) and the number T of distinct
whole-component trajectories together. Count summaries for graph ordering come from that same trace.
[PD28](#pd28) rebuilds these schedules for relationship evidence.

<a id="label-posterior"></a>
**The label posterior.** The painting stores, per sample and bin, the release chain's PAIR_MASS_TOP largest
posterior masses of unordered label pairs with both tracks copying faithfully. A bin's true label pair is one of them
with its mass or, with the remainder 1 − (sum of the masses), any other pair or a panel-error copy; a BACKGROUND or
unanchored label carries no founder class. The released labels are evaluated under this mixture by bin-local class
at the selected markers, as the schedules compare them: with c_0, c_1 their local classes,
u = 1 − (mass of the pairs whose classes are the multiset {c_0, c_1}) is the probability that the released pair is
wrong; for c_0 ≠ c_1, v_t = 1 − (mass of the pairs carrying c_t) that label t is wrong; for c_0 = c_1 = c,
v_0 = v_1 = 1 − (1/2) Σ mass × (copies of c), the expected share of the two copies that is wrong. The
remainder counts as error mass: a wrong class goes wherever the consumer's error law sends it (PD06's mismatch, PD28's
isolated error, PD29's error patterns). On the repaints of nine known-truth designs (adq, bc8, d3p2, sr003, tc, ti2,
ti10, famhsc, famhsd) u of the decoded pair rises with its true local-pair error on every design; at released bins it
misses fewer wrong pairs at u < 1e-4 than the painting's untempered label-error statistic h (1-77 % against 48-86 %)
but is 3-8 times overconfident between 1e-3 and 0.1, so each consumer keeps its floor: the allowance is the larger of
the run's estimated rate and the posterior's error. Bins without both released labels do not emit. Reading them
through the posterior was tried on pedigree replays of five designs: decoded labels in the minimum-switch trace
raised the contaminated design adq's painted junctions per Morgan from 2.4 to 3.9 (median); the trace's classes
evaluated under the mixture at every bin set aside all 190 of adq's guard witnesses (65 before), withheld a true edge
at a pair score of −17 nats and raised its genotype errors by 1 %. The posterior there is not calibrated enough to
emit.
Cost O(N B P) per component, no K dependence beyond the schedules'.

The direction evidence is the joint likelihood of the two samples' scheduled homologues, defined in
[PD06](#finite-continuous-direction). Reset its four-state phase law independently at each component.

Implementation: [stages/pedigree/scores.py](../../haplotype_reconstruction/stages/pedigree/scores.py),
[science/pedigree/junctions.py](../../haplotype_reconstruction/science/pedigree/junctions.py),
[science/pedigree/transmission.py](../../haplotype_reconstruction/science/pedigree/transmission.py),
[science/pedigree/block_scoring.py](../../haplotype_reconstruction/science/pedigree/block_scoring.py).

Parameters by name: `mismatch_probability`, `transmission_switch_floor`. Values and rationale are in the
[generated parameter reference](../reference/parameters.md). The founder-mosaic junction probability is derived
from theta and T, rather than set by an additional parameter.

Cost and scope: schedule construction O(N B T²) time and O(B T²) traceback workspace per active sample;
likelihood O(D B) time with four states and constant workspace per dyad. Stored direction inputs take O(N B).

<a id="ps20"></a>
## ps20 Full-marker exclusion e-value

At jointly observed sites compare opposing homozygote evidence with the best Mendelian-compatible genotype pair, both scored under the observation model. Average products over the fixed bets and deduplicated whole-contig/half-overlapping windows. The genome e-value is the weighted mean sum_k w_k E_k over the analysed contigs, with w_k their configured material m_k(L_k) - m_k(0) over the total (the run map and its fallback-rate tails; L_k the last evidence position): fixed before any genotype is read, so under the site-independence and observation-model assumptions below the mean is an e-value under any dependence between contigs (linearity of conditional expectation). Uninformative contigs keep their weight; a contig without material has weight zero and no task. For certifiable dyads, release uses the genome lower endpoint. An interval straddling the threshold requires exact refinement.

The site ratio (4.22 A11) mixes each genotype likelihood using the sample's outlier rate and
the shared allele-misread rate. Its numerator averages the joint likelihood for the two opposite
homozygote pairs. Its denominator is the largest joint likelihood over the seven Mendelian-compatible
pairs. The unit-expectation bound requires normalized observation channels that factor given the
dyad's genotypes, with the rates and redraw laws externally fixed conditional on the information used
for that bound. Products across sites also require a conditional bound given earlier observations, as
with independent sites under the stated model.

At markers with repaint predictions, the redraw law uses the site sum minus both dyad members'
predictions, divided by the number of other libraries. The repaint and fitted rates can still depend
on the dyad. At uncovered markers, or with fewer than three libraries, the evidence law excludes
only the scored sample and may include its partner's reads. This dependence can break the numerator's
joint normalization. The threshold-crossing certificate remains a numerical bound on the score.
A dyad with an unresolved allowance or a sample likelihood range reaching `exclusion_epsilon_flag` gets
a working score with `certifiable` false and stays compatible for the count decision. The
exclusion summary reports how many samples are flagged (`unresolved_rate_samples`).


Measured on truth (lab422/r4a, 4.21 release-matrix and G1i saved roots): with independent sites and per-sample redraws, heterogeneous, clustered and misspecified arms included, no true parent was excluded among 2,556 true parent-offspring pairs, with margins unchanged from 4.21. Two departures from the cell model are not absorbed by a per-sample rate. Shared reads make runs of sites overconfident (on 30-kb simulated libraries, a few molecules from one homologue read a heterozygote as homozygous at consecutive sites), and the score then excluded 7 true parents; all were in libraries flagged for read sharing below, which never certify. A long hemizygous tract (a deletion carried by parent and child) excluded a synthetic true parent from about 435 opposite-homozygote sites over 0.7 Mb at 10.5x (4.21: about 1,260 over 1.45 Mb).

The exclusion identity binds the fitted rates, their likelihood ranges, the unresolved-rate flags
and the read-sharing flags.

For eligible dyads, the scorer bounds the site ratio over the two library ranges. The numerator,
each compatible denominator product and the numerical floor are separately affine in each
rate. Each quantity at an interior pair of rates is the same weighted interpolation of
its values at the four corners. At every corner the numerator is at least the smallest
corner ratio times each denominator term. Interpolating preserves each inequality, so
the smallest corner ratio also bounds the site ratio throughout the two ranges. Sites can
favour different corners. The scanner uses the smallest corner ratio in each bet. Bets
increase with the ratio, and the window products and positive weighted averages preserve
the bound. A crossing therefore holds for every pair of rates in the two ranges. The
envelope can fall below the minimum score attained with one fixed pair across the genome.

The e-value is only as valid as the plug-in rates. At confident homozygous sites an understated rate inflates the per-site null expectation by about the ratio of the true to the modelled rate; in a simulation with rates understated tenfold at depth 25, a true parent reached 9.0 nats against a 10.4-nat threshold. The rates are calibrated on the painting's sites and applied to every evidence site; that transfer is an assumption, not a measurement.

The scalar exclusion e-value is invalid under read sharing because successive site bets can depend on the same
molecules. In the 4.21 LR replay the sound physical-split bound made every bet after the first grid row at most one
on a contig with a sharing sample, giving no practical exclusion power there. For longbc F1_14 against F3_21,
the guarded genome upper endpoint was −8.283 nats at a threshold of 9.680 nats, versus a scalar lower endpoint
of 12.396 nats. The guarded scan used 3,341 CPU seconds on TroMau, or 11.37% of pedigree CPU.

A sample is flagged when its library has survival status `fitted` in the painting calibration's `read_libraries`
record on any analysed contig. A dyad with either sample flagged receives the full scalar working score with
`certifiable` false. It remains compatible for the count decision regardless of its score. Two C2 samples, in
libraries without detected sharing, use the likelihood-range score and certificate. Setting `[painting] read_classes = 1` explicitly bypasses read-sharing
detection. Scalar exclusion certification then depends on the configured conditional site-independence
assumption, including when sequenced fragments span several sites. The exclusion record identity
binds the sample flags.

The site ratio, joint observation and sample-level eligibility are symmetric under swapping the two samples.
Evaluate each requested unordered dyad once per contig. Publish both endpoints and the full jointly observed
count in the original directed request order, with the target prefix and any guard-only suffix intact.

Implementation: [stages/pedigree/exclusion.py](../../haplotype_reconstruction/stages/pedigree/exclusion.py), [science/pedigree/exclusion.py](../../haplotype_reconstruction/science/pedigree/exclusion.py), [science/pedigree/exclusion_bound.py](../../haplotype_reconstruction/science/pedigree/exclusion_bound.py).

Parameters by name: `alpha`, `bet_sizes`, `window_widths_bp`; painting calibration fits the per-sample outlier rates and flags ranges reaching `exclusion_epsilon_flag`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(U L) for the marker scan over U distinct unordered dyads and L markers. The published arrays have one entry per directed request row.

<a id="ps21"></a>
## ps21 Completed-window exclusion certificate

For each distinct dyad, visit sites in order, saving starting-window prefixes before evaluating completed windows in stable stop order. For a certifiable dyad, subtract the declared numerical guards and stop early only when the completed-window lower bound plus the contig's log weight proves the genome threshold (log w_k + log E_k >= threshold). Finish and reduce bets in the reference order when early certification is unavailable or the bound falls short. Reuse the resulting point interval or certified interval with an unbounded upper endpoint for each requested direction. The observed count covers the entire contig even when the certificate stops the score scan early. Publish exclusion only when count-release target dyads exist.

Implementation: [science/pedigree/exclusion_bound.py](../../haplotype_reconstruction/science/pedigree/exclusion_bound.py), [science/pedigree/run.py](../../haplotype_reconstruction/science/pedigree/run.py).

Parameters by name: `alpha`, `bet_sizes`, `window_widths_bp`, `exclusion_dyad_batch`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: At most the full bet/window dyad scan; certification can stop a dyad after a completed window proves the threshold.

<a id="ps22"></a>
## ps22 Scoring orchestration, records, identities and resume

Publish prepared, selective-screen, M2 ranking, piece-score and exclusion records under their distinct checked identities. A score identity binds the scoring parameters, the material partition rule and the contig's placement on the genome axis (offset, last unit, cut list and genome-wide uniform-fallback flag), never the regime or release thresholds; an exclusion identity binds the contig's log weight. Reuse the selective screen as a whole, other products at their declared contig granularity, and rebuild the deterministic candidate panel from records. Keep state counters distinct from timing diagnostics. Worker count, completion order, resident caching and memory pacing cannot alter scientific values or admission.

Ranking and piece scoring re-read their CPU teams between batches. Tiles of one child's candidate rows reuse its
bin transfers and the scalar products of adjoining rows that share their first parental source. Tiles are assigned
to the live team according to observed markers and class widths, keeping each forward chain in bin order. Independent
contig tasks share the node's CPU budget and publish their own complete records. A scattered caller can also score
contiguous child ranges of a contig, then join the ranges in the original pair order and publish one complete record.
The panel gathers the same upward-rounded chromosome keys in either case.

Implementation: [stages/pedigree/exclusion.py](../../haplotype_reconstruction/stages/pedigree/exclusion.py), [stages/pedigree/prepare.py](../../haplotype_reconstruction/stages/pedigree/prepare.py), [science/pedigree/run.py](../../haplotype_reconstruction/science/pedigree/run.py), [stages/pedigree/records.py](../../haplotype_reconstruction/stages/pedigree/records.py), [contracts/pedigree.py](../../haplotype_reconstruction/contracts/pedigree.py).

Parameters by name: `preparation`, `scoring`, `exclusion`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Task/record orchestration plus the costs of prepared components, bounds, scores and exclusion; no extra search.

<a id="pd01"></a>
## pd01 Candidate universe (every sequenced sample)

Construct the unrestricted candidate universe: every sample is a child target and every other sample an eligible parent. Use the full eligible multiplicities for state priors, independent of the bounded pair panel. Require unique sample IDs and sufficient sample count. Cohort, sex, generation and metadata labels supply neither eligibility nor parentage truth.

Implementation: [contracts/pedigree.py](../../haplotype_reconstruction/contracts/pedigree.py), [science/pedigree/api.py](../../haplotype_reconstruction/science/pedigree/api.py), [science/pedigree/eligibility.py](../../haplotype_reconstruction/science/pedigree/eligibility.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd02"></a>
## pd02 Decision input assembly: eligible-edge stacking and configuration rows

Decode contig score records one at a time, copying eligible edges in child-major/ascending-parent order. Require identical junction-dyad order across contigs. For each child enumerate M0, ascending M1 identities and canonical panel M2 pairs in that order. Keep full and scored state multiplicities separate. Indexing arrays are C-contiguous; use the composite log likelihoods as supplied.


Implementation: [science/pedigree/stacking.py](../../haplotype_reconstruction/science/pedigree/stacking.py), [stages/pedigree/records.py](../../haplotype_reconstruction/stages/pedigree/records.py), [contracts/pedigree.py](../../haplotype_reconstruction/contracts/pedigree.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(C (N² + T)). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd04"></a>
## pd04 Weighted genome likelihood

For each configuration, sum its material-unit log likelihoods weighted by the fit's unit multiplicities. The
sum is correctly rounded and order-independent, retaining small contributions across array layouts and workers.
Omit units with zero weight before multiplying, so a zero-weight unit with log likelihood −inf contributes
nothing. A positive-weight unit with log likelihood −inf makes the aggregate −inf. The weighted likelihood
is a composite because neighbouring units on a chromosome can be correlated.

Implementation: [science/pedigree/selection.py](../../haplotype_reconstruction/science/pedigree/selection.py).

Parameters: the fit's unit weights. This unit has no additional independent setting.

Cost and scope: O(H A) over H units and A configuration rows.

<a id="pd05"></a>
## pd05 Exposure gate and units

Require every named edge and M2 pair to meet inclusive Morgan-weighted exposed-bin, Morgan-weighted exposure-fraction and unit thresholds ([ps17](#ps17)), with no tie band. Each exposed material unit counts one, once even when bootstrap weight repeats it. An untestable row retains M0 as its state score and has no finite identity score. Validate edge membership and required exposure fields.

Implementation: [science/pedigree/selection.py](../../haplotype_reconstruction/science/pedigree/selection.py).

Parameters by name: `minimum_edge_exposed_bins`, `minimum_pair_exposed_bins`, `minimum_exposed_fraction`, `minimum_exposed_units`, `nominal_bin_morgans`, `preparation`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(H (E + T)). These terms describe the unit's work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="finite-continuous-direction"></a>
<a id="pd06"></a>
## pd06 Joint-transmission orientation evidence and the direction correction

For an ordered dyad (child c, parent p), score the joint likelihood of their four scheduled homologues.
One homologue of c is a meiotic copy of p's two scheduled homologues. The hidden state is (h, s): which child
homologue is copied, and which parental homologue the meiotic selector carries. At the start of each component
these four states have independent uniform probability 1/4. Direction-common founder starting factors are omitted.
At a bin boundary, the selector stays with probability 1 − theta and switches with probability theta, using the
prepared meiotic selector probabilities (numerically bounded by `transmission_switch_floor` and 1/2).

At an informative bin the emission is 1 − m if the copied child's and selected parent's local painted classes
agree, and m otherwise, with the bin's allowance m = min(1/2, max(m_run, v_c + v_p)): v the label posterior's
probability that each sample's matched homologue's painted label is wrong ([the label posterior](#label-posterior),
4.36; A9). The floor m_run is the run's own label mismatch
([label allowances](#label-allowances), 4.35); `DirectionParameters.mismatch_probability` (0.01, 4.20's constant) is
read only by a run that links no pair. These
allowances are data-dependent working scores: penalties stay finite and one bin's contrast is bounded, but no union
bound or validity under any dependence is claimed. If either sample
has an unknown painted label in that bin, the copy emission is 1: the bin supplies no class comparison. Scheduled
continuity and mosaic transition terms remain in the calculation through those bins.

The direction leaves three homologues unexplained by copying: p's two and c's other one. Each is a founder mosaic.
At a boundary its trajectory stays with probability 1 − theta; a specified change to another trajectory has
probability theta / (T − 1), derived by dividing the change mass uniformly over the other T − 1 distinct
whole-component trajectories. This is not a free junction-rate constant. When T = 1, no trajectory change is
possible. At each boundary, preserve only homologue alignments that minimise that sample's switches, averaging
straight and crossed alignments equally when tied. Apply this independently to parent and child. Sum over the
four-state paths exactly, with one scale per child homologue: each child homologue's two selector masses are
normalised on their own and that chain's natural log mass is carried beside them; the two chains are brought to a
common scale only at an ambiguous child alignment, where they mix, and the total is the log-sum of the two chains.
Add independent component log likelihoods. The stored quantity is `transmission_log_likelihood`, in nats; a material
unit receives the growth of the log total mass over its bins. The sum is not rescaled jointly across the four states:
the two child homologues exchange mass only where the child's alignment is ambiguous, so over a long stretch one of
them can fall more than the float64 range (about 745 nats) behind the other and still explain the rest of the
component better (a chain that far behind at an ambiguous alignment contributes nothing there and takes the leading
chain's mass: exact to rounding).
Releases up to 4.34 rescaled the four masses together at every bin, dropped that homologue for good and returned
totals up to thousands of nats too low on 1–14 % of the (pair, chromosome, orientation) units of the validation
designs (at the allowance floor 0.01 a homologue is lost after about 160 net mismatching bins); the unit cap of the
direction model kept every released call the same on the six designs replayed.

<a id="label-allowances"></a>
**Label allowances (4.35).** Two consumers price a wrong painted label of a linked parent-offspring pair, and each
reads the rate of the event it prices, estimated once per run, without labels, from the pairs the neutral fit below
links as parent and offspring (the fit without any direction evidence: before every release decision, and
independent of both allowances).

- *The direction kernel's mismatch m_run, also the family transmission vote's per-label floor ([PD29](#pd29)).* The
  kernel's own allowance on the linked pairs. Every contig stores its transmission blocks at the values of
  `direction_mismatch_grid` (half decades from 1e-6 to 0.1: a numerical resolution, not a model constant); the
  estimate is the grid value with the largest profile log likelihood of the linked pairs, each pair scored in both
  orientations and counted in its better one (no orientation is known yet), plus the log prior below. The parabola
  through the three grid values around the maximum is recorded as the grid's refinement check.
  The decision reads the blocks stored at that value. This is not the rate of a wrong label: the kernel also pays
  where two nearly identical panel classes carry one haplotype, over whole stretches of a few units; on the
  validation designs it is 1.4e-5 (clean short reads) to 1.7e-2 (contaminated reads), where truly copied homologues
  carry different classes in 1e-5 to 8e-4 of the bins.
- *The relationship model's isolated error of a pair unit ([PD28](#pd28)).* (x + 1/2) / (sum(1 − q) + 1 / (2 d))
  over the linked pairs' bins with both released pairs known, each weighted by w = max(0, 1 − u_a − u_b) (4.36):
  x the weighted bins where the two pairs share no local class, q the cohort chance of a shared class at the bin
  (1 − q is the chance that a wrong label shows), d the declared `isolated_error`. The unit's isolated error is
  max(floor, u_a + u_b), so the floor prices the incompatibility the label posterior does not already explain: a bin
  counts with the posterior's probability that both its pairs are right (1 at a confident bin). On the validation
  designs it is within a factor of two of the rate measured on the true pairs on 22 of 25 (3e-6 to 1.3e-3 per bin).

*The prior.* Each estimate is the posterior mode of its rate under the prior m^(1/2) exp(−m / (2 d)), d the declared
value of that rate: the half count of the Jeffreys (continuity) term of a rate estimated from a count, with the prior
exposure 1 / (2 d) that puts the prior's mode at the declared value; no constant is added. An estimate that the data
cannot resolve therefore does not replace the declared value: with exposure tending to zero both estimates are the
declared values exactly; pairs that show no event in exposure E give 1 / (2 E + 1 / d); with the exposures of real
runs (1e5 to 1e6 bins) the prior moves an estimate by less than 0.5 %. For the pair unit the mode is the closed form
above; for the kernel's mismatch the log prior (1/2) log m − m / (2 d) is added to the profile. Nothing bounds an
estimate from below except the material: a clean run with much material and no event gets an allowance near 1 / (2 E)
(3e-6 on a simulated clean short-read design). What then limits an over-confident allowance is the rest of each
model, which stays as declared: a unit's allowance is the larger of the estimate and the painting's own stated label
uncertainty at the bin; the relationship model explains an incompatible bin by its failure process whenever that is
cheaper (at the declared process a failure of one bin costs about 2.5e-4 on bins of 0.2 cM, so an allowance below
that changes a linked pair's log likelihood by at most about 1.5 nats per lone incompatible bin against the declared
1e-3); and its trio units keep the declared `isolated_error`.

*What the pair estimate is fitted on.* The pooled pair rate is fitted on the pairs that the sibling guard then tests
under the parent-offspring hypothesis, and it counts every incompatible bin of those pairs as an isolated error,
including bins inside a failure tract, whose process stays declared. Both push in known directions: tract bins raise
the estimate, and selecting the linked pairs lowers it, because the pairs a fit links are the cleaner ones (on the
validation designs the rate on the released pairs is below the rate on all true pairs by at most 2.5 times). The
estimate does not use the guard's verdicts, and the guard's alternative processes are not fitted.

Both count equalities of bin-local painted classes, which exchanging the REF and ALT labels does not change. Two
things stay declared. The relationship model's trio units keep `isolated_error`: true full-sib trios fail at 0.04 to
26 times the pair rate between designs (above the declared 1e-3 on contaminated and structured designs), trios of
released sibships miss the sibships whose parents are not sequenced, trios pooled within relatedness families are
dominated by a single non-sib trio, and a mixture over the model's own four processes is biased low where the errors
sit in few trios. The failure process (`failure_region_rate`, `failure_region_length`) stays declared: an entry rate
and a length are not identifiable from the 0 to 60 incompatible bins a run's linked pairs show. A run whose neutral
fit links no pair with known bins keeps the declared values; it has no edge to orient or test. The allowances in
force, the counts and the profile are written to `pedigree/summary.json` (`label_allowances`).

For each material unit compare the forward and reverse joint log likelihoods, d = log L(c ← p) − log L(p ← c).
A unit's contrast carries direction only through the transmitting meiosis: where the transmitted homologue shows a
crossover the reverse direction pays mismatches and d is large; where it shows none, forward and reverse explain
the same mosaics and d is near zero, unless painting noise on the shared homologue makes it large either way. A
decisive contrast is therefore the transmitting meiosis with some probability rho and a fair coin otherwise, and
rho depends on the paintings. With epsilon the unit's painting-failure probability and pi = (1 − epsilon) rho, the
unit's robust orientation log odds are

`v = log[pi sigmoid(d) + (1 − pi)/2] − log[pi sigmoid(−d) + (1 − pi)/2]`,

capped at ln((1 + pi)/(1 − pi)). epsilon follows the relationship model's two-state failure process on the
working map ([PD28](#pd28)): failure regions start at lambda = `failure_region_rate` per Morgan and end at
mu = 1/`failure_region_length` per Morgan; from its stationary law the probability that a region touches a unit of L
working Morgans is epsilon(L) = 1 − mu/(lambda + mu) exp(−lambda L) (a 1-Morgan unit: 0.182 at the shared failure process, 0.2 per Morgan and 0.0025 Morgan; [the unexplained copy](observation.md#ux01)). With rho = 1 a
1-Morgan unit is capped at 2.30 nats; with rho = 0.76, a typical value on low-coverage simulated paintings, at 1.46.
Scope of epsilon: it protects against the short painting failures of the relationship model only. The optional
window cap bounds a chromosome-wide failure's votes without counting chromosomes: with `window_morgans` W > 0 the
units are grouped into consecutive windows of W working Morgans along the unit axis and each window's summed log
odds is capped at `window_cap` (ln 39) before the windows are summed; it is off by default (W = 0).

A linked pair's units are either all informative or all fair coins. They are coins when the pair is a symmetric
relative that the configuration evidence links in place of a parent (full sibs, half sibs and cousins vote a fair
coin at every magnitude of d), or a parent-offspring pair whose crossovers are invisible in the paintings. Let eta be
the run's share of linked pairs whose units are coins, e = `pair_failure_probability` the pair-level failure, Pf the
product over units of the probability of each unit's sign under the forward orientation, Pr its mirror image and
C = 2^−n. The pair law is

`P(D | forward) = (1 − e − eta) Pf + (e/2)(Pf + Pr) + eta C`,

and its mirror image for the reverse. A fit with unit multiplicities w needs two unit-additive sums, L = sum w v and
G = sum w log cosh(v/2): the two orientations' log likelihoods against a coin are A = L/2 − G and B = −L/2 − G, and
the fit's effective orientation log odds are

`L_eff = log[(1 − e − eta) e^A + k] − log[(1 − e − eta) e^B + k]`, `k = eta (e (e^A + e^B)/2 + 1 − e)`.

The direction correction of the family terms, ln 2 + ln((1 − e) sigmoid(L_eff) + e/2), is then exactly
log[P(D | forward)/P_ref(D)] with P_ref the mean of the two orientations: direction evidence splits the support of a
link between its two orientations and never changes the support of the link. Coin data drive A and B down linearly
in the number of units while L only wanders as its square root, so a symmetric relative's random walk does not
accumulate (L_eff tends to zero); an informative pair keeps L_eff near L. Because L and G are sums over units, the
leave-one-unit-out shortcut and the bootstrap multiplicities stay exact.

**The run estimates rho and eta from its own linked pairs.** No constant states how reliable a run's paintings
are. One additional full-data fit leaves every pair's direction evidence out; the pairs named in its samples' local
configurations are the reference pairs: the pairs the configuration evidence links as parent and offspring. The same
fit gives each reference pair a structural orientation S0 (its orientation log odds without direction evidence),
used as the prior w = (1 − e) sigmoid(S0) + e/2 of the pair's orientation. The marginal likelihood of the reference
pairs' unit signs given their magnitudes is

`sum_i log[(1 − eta)(w_i Pf_i(rho) + (1 − w_i) Pr_i(rho)) + eta C_i]`.

With uniform priors on rho and eta, the estimates are the posterior means, summed on fixed grids of midpoints
(`direction_reliability_grid` by `direction_coin_share_grid`; no optimiser, no random draw). For a pair of known
orientation the count of right votes is binomial with the informative probability, and with probability 1/2 for a
coin pair: a two-component binomial mixture, identified once pairs have three or more compared units (every assessed
run has at least five). The likelihood is flat where rho tends to 0 or eta to 1; both state that the run has no
direction evidence. With few reference pairs nothing is replaced by a default: without any, the posterior is the
prior (rho = eta = 1/2: a 1-Morgan cap of 0.97 nats and half the pairs presumed coins), and n clearly informative
pairs leave eta near 1/(n + 2). A run that cannot show that its direction data are informative gets little
direction evidence. The estimate reads no sample name, cohort, relatedness family or released edge, and the
reference pairs are not treated as true pairs: the mixture decides which of them are informative. rho and eta are
run constants, estimated once on the full data; every resampled fit conditions on them, as on the preparations.
They are recorded with the junction evidence (`reliability`, `coin_share`, `reference_pairs`,
`reference_units`).

Require positive bins and callability. Jointly impossible or exactly equal directions contribute zero. Sum in
unit order with resampling multiplicities, then apply the pair-failure direction correction to finite configuration
scores, which the birth-order layer ([PD08](#pd08)) then reads. Resampling and release rules retain their existing
definitions; the relationship guard is defined in [PD23](#pd23). The junction-density `order_probability` in [PD07](#pd07) still supplies graph search
order and reports; it is a separate quantity. This intermediate direction evidence differs from the released
orientation log odds ([PD08](#pd08)).

**Identifiability limit.** A parent-offspring pair sharing one unrecombined homologue on every chromosome is
near-neutral under this evidence. Alternative mismatch paths can leave residual direction odds of a fraction of a
nat rather than exactly zero. The shared homologue itself does not identify direction, and the trio likelihood
decides these cases. A child homologue that recombines the parent's two can supply direction. Painted junction
totals do not identify biological ages in an inferred founder frame.

**Limits of the direction evidence.**

- *Ancestral relatives vote like parents.* Grandparents, double grandparents and uncles or aunts point
  ancestor-to-descendant in 64 to 75 % of their units on known truth. Linked in place of a parent they count as
  informative pairs, lower the run's rho slightly and stay oriented. No direction statistic separates them from
  parents.
- *Few units cannot tell a sibling's run from a parent's votes.* Five equal signs have probability 1/16 under a
  coin. In small families at 5 to 8 Morgans a released single-parent edge can be a full sib whose few units happened
  to agree; such edges should be read as "parent or close relative". The coin component removes the accumulation
  over many units, not this.
- *Pedigree loops.* For the child of a parent-offspring mating the child's other homologue is also identical by
  descent with the parent, the reverse transmission explains the paintings as well, and the unit votes can oppose
  the true orientation. The pair-level failure keeps the direction correction within ln((2 − e)/e) = 4.60 nats,
  and the configuration evidence of such children (two sequenced parents) decides.
- *The released orientation follows from the birth-order posterior.* The released orientation log odds
  ([PD08](#pd08)) are log P̂(p born before c) − log P̂(c born before p) over the full fit's kept sweep-end orders,
  counts smoothed by half, so bounded at ±8.29 nats with 2000 kept sweeps. A named parent precedes its child in every
  order consistent with the row, so P(p before c) ≥ P(X_c names p). Release requires the smoothed full-data order
  log odds to reach `RELEASE_LOG_ODDS` (ln 999), corresponding to `orientation_reversal_probability` of 0.001.
  The bootstrap and leave-one-unit-out fits check support across changes in the evidence. The direction model's
  structural prior (above) reads the same
  statistic from the neutral fit. Where the configuration evidence orients a pair wrongly and the direction evidence
  is weak, the edge can still be released reversed: honestly weak direction evidence cannot veto it. On the 16
  known-truth replay roots of the 4.22 build (N = 60–120, standard and low material) the released calls at the decision had no
  direction error apart from one known edge of the zero-stress design; the 4.21 statistic's wrong-sign rate on
  calibration layouts (0.13 % of linked true pairs) belongs to a different statistic and was not re-measured for this
  one.
- *Few linked pairs.* With few reference pairs rho and eta stay near their priors and the run gets little
  direction evidence. The estimate conditions on the full data; resampled fits do not propagate its uncertainty.

Validation uses constructed schedules, independent Python path sums, homologue-order symmetries, saved likelihood
and decision replays, and known-truth simulations: the run's estimate against the same fit on true pairs with
known orientation (median absolute difference in rho at most 0.001 in every design and material band of the
calibration layouts except small families at low material, 0.014), and the stated direction support against truth on held-out simulations. Inspect lost, gained
and reversed true edges separately because net edge counts can hide losses. Direction log odds affect released calls
and edges, along with subsequent phase and recombination outputs.

Implementation: [science/pedigree/transmission.py](../../haplotype_reconstruction/science/pedigree/transmission.py),
[science/pedigree/orientation.py](../../haplotype_reconstruction/science/pedigree/orientation.py).

Parameters by name: `mismatch_probability`, `transmission_switch_floor`, `failure_region_rate`,
`failure_region_length`, `window_morgans`, `window_cap`, `pair_failure_probability`,
`direction_reliability_grid`, `direction_coin_share_grid`. Values and rationale are in the
[generated parameter reference](../reference/parameters.md).

Cost and scope: O(D B) for the likelihood and O(H U) for the unit contrasts and their log cosh (one more H by U
array in memory, not stored); the run's estimate costs one full fit without resampling and O(H P G) arithmetic
for P reference pairs and G grid points. The likelihood has four states, independent of founder count once the
schedules are built.

<a id="pd07"></a>
## pd07 Junction-density order probability (graph visit order, role probability)

The contrast, variance and comparison-count condition apply to the material-unit rows in every regime. LOBO
removes the omitted unit's four additive moment contributions before normalization.

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Compute a weighted junction-density contrast over material units with common callability, including missingness variance. Insufficient total weight leaves a neutral order probability; otherwise use the weighted sum, not its mean, in the normal approximation. This retained heuristic supplies the role probability and the reporting order of the selected rows; it decides no row.

Implementation: [science/pedigree/orientation.py](../../haplotype_reconstruction/science/pedigree/orientation.py).

Parameters by name: `order_minimum_unit_weight`, `order_variance_offset`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(C N²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd08"></a>
## pd08 Birth-order layer: the latent birth order inside every fit

Every sample has an unknown birth order π, all N! total orders equally likely a priori, and a parent is born before its child. Given π, a configuration row r of child c is admissible when every parent it names precedes c; rows that name no parent (M0) and exposure-untestable rows are always admissible. With w_r = exp(score_r + direction_r − log m_r), the configuration's genetic score ([pd04](#pd04), [pd05](#pd05)), the orientation term ([pd06](#pd06)) and m_r the full multiplicity of r's state (states weigh equally here; the configured state priors act in [pd12](#pd12)), the joint posterior is P(π, X) ∝ Π_c w_{X_c} 1[X_c admissible under π]. Over configurations P(π) ∝ Π_c Z_c(π), Z_c(π) the sum of w_r over c's admissible rows; over orders the prior weight of a pedigree is proportional to its number of consistent birth orders (the birth-order prior). Every pedigree consistent with an order is acyclic, so no separate acyclicity rule enters. The prior favours shallow pedigrees: for a child whose named parents are otherwise unconstrained a one-parent row carries 1/2 and a two-parent row 1/3 of its M0 row's prior weight, and a full sib named as a parent costs log 2 against the true pair; the cost of a two-parent row grows with the generations of named parents above it, about log(2L + 1) for L layered parental pairs (log 3 among founders, log 5 for an F2 child, log 7 for an F3 child; log(L + 1) along a single-parent chain). True pairs usually lead the M0 row by tens of nats, so these factors weigh deep against shallow explanations, where the reversal errors of a likelihood alone arise, and rarely decide M0 against a parent row; where they do (a weak late-generation child at low depth or material) the call is conservative, M0 instead of a parent, and such a child is rarely releasable. The layer reads no cohort or sex label; every sample is a candidate parent of every other. It replaces 4.21's reciprocal cavity messages, short-ancestry path factor and greedy acyclic repair.

Each fit (the full data, the direction model's neutral fit, every bootstrap and leave-one-unit-out fit) samples π exactly by Gibbs sampling: each sweep visits the samples in a fresh random order and reinserts each at an index drawn from its exact conditional, proportional to Π_c Z_c with the sample at that index. After the burn-in each sweep adds the Rao-Blackwellised P(X_c = r | π) = w_r 1[r admissible] / Z_c(π); their mean P̂(X_c = r) gives the configuration scores log P̂ + log m_r, so the marginal state evidence of [pd12](#pd12) is the sampled state posterior. The kept sweep-end orders give every fit's consensus birth order (each sample's mean number of predecessors, its mean position), which the joint read ([pd13](#pd13)) uses, and in the full fit only each pair's order counts, from which the release orientation log odds log P̂(p before c) − log P̂(c before p), counts smoothed by half ([pd06](#pd06)).

Each move is incremental: a sample's own rows are binned by their later-born named parent, and for each child naming it only that child's rows naming it are visited; Z_c without them is the maintained Z_c minus their weight unless that keeps less than `cancellation_guard` of Z_c, when it is recomputed exactly. The N insertion weights come from one linear scan of ratios each at most 1, with no exponential or logarithm; every Z_c is recomputed exactly at each sweep end. Weights stay linear relative to the child's best always-admissible row; a row more than `max_weight_span` above it raises the reference. The full fit's raised references and guarded recomputes are recorded in the product's `birth_order` record. Above about 1,345 nats of margin P̂(M0) underflows to 0 and M0's log evidence reports as −inf; no decision changes.

Each fit draws from its own PCG64 stream (`pedigree.order.chain`), keyed by SHA-256 of its unit multiplicities and its left-out unit under the run's `bootstrap_seed`, in a fixed order (the initial order, one visiting permutation per sweep, one uniform per move): results depend on neither thread count, process count nor task order. The permutations are drawn over the samples in sorted-identifier order, as the relationship reference stream is, so reordering the input's columns does not change the realisation; renaming samples does, so reversal and renaming checks are judged within the seed spread. Monte Carlo error on P̂ is about √(P̂(1 − P̂)/S_eff), about 1 % of P̂ for a row near one half; at 400 kept sweeps the state-evidence margin of a near tie varies by about 0.12 nats between streams, so a child whose resample support sits within one draw of a release threshold can be released under one stream and not another; a run's stream is fixed, so its decisions are reproducible. Exactly tied configurations (equal likelihood and prior weight) are split by the chain's realisation, not routed by the tie protocol ([pd11](#pd11)). Each move equals a brute-force replay of the exact conditional, and long-run estimates equal exact enumeration over all N! orders for N ≤ 7 within Monte Carlo error.

Implementation: [science/pedigree/order.py](../../haplotype_reconstruction/science/pedigree/order.py), [science/pedigree/order_parameters.py](../../haplotype_reconstruction/science/pedigree/order_parameters.py).

Parameters by name: `burn_in_sweeps`, `resample_sweeps`, `full_sweeps`, `cancellation_guard`, `max_weight_span`, `pair_failure_probability`, `bootstrap_seed`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: per sweep O(A + Σ_s A_s + N) in resampled fits and O(A + Σ_s A_s + N²) in the full fit (A rows, A_s rows naming sample s, N² the full fit's pair order counts), about 34 ns per row-sweep: 0.14–0.7 s per resampled fit at N = 80–116 (0.1–2.6 % of 4.21.0's pedigree-stage CPU) and about 3 s at N = 320. One chain is sequential, so a fit runs on one thread; fits are independent and run in parallel across the resampling workers.

<a id="pd11"></a>
## pd11 Tie-aware winners, tie tolerance and the full-fit tie census

Scan rows for the first strict finite maximum and runner-up. Abstain when their margin is within the magnitude-aware winner tolerance, including exact ties of the values compared; never use row index to resolve a scientific winner. Rank-probability groups instead anchor at their first value. The explicit recorder captures only the full-fit/state/informative census; diagnostics never enter resampled selection.

The fits' configuration scores are the birth-order layer's sampled posteriors ([pd08](#pd08)), whose Monte Carlo error is far above the winner tolerance. Configurations tied exactly in the evidence (equal likelihood and prior weight) therefore reach the winner scan already split by the chain's realisation, and the scan abstains only where the sampled values tie. For such ties the complete view ([pd19](#pd19)), the unresolved and release reason codes and the full-fit tie census depend on the Monte Carlo realisation. Released calls do not: a release needs leave-one-unit-out and bootstrap support, each fit on its own stream, so an exact tie splits the support and stays unresolved, and the count release ([pd22](#pd22)) can only withhold a count on a complete row that disagrees with the supported parents.


Implementation: [science/pedigree/ties.py](../../haplotype_reconstruction/science/pedigree/ties.py).

Parameters by name: `contrast_ulp_factor`, `noise_floor`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(n). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd12"></a>
## pd12 Marginal state, then identity

Marginalise configuration scores by state using full eligible multiplicities and configured state priors. First require a unique finite parent-count state, then a unique finite identity within that state. Preserve separate unresolved-state and unresolved-identity reasons. These local choices go to the joint read ([pd13](#pd13)).

Implementation: [science/pedigree/selection.py](../../haplotype_reconstruction/science/pedigree/selection.py).

Parameters by name: `state_priors`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(A). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd13"></a>
## pd13 Joint read

The local choices of [pd12](#pd12) read the birth-order posterior child by child; where they form a DAG they are the fit's pedigree. Marginal choices of different children can still form a cycle (two siblings each naming the other with posterior near one half). The children on a cycle (strongly connected components of the chosen parent → child edges) then take their marginal state and identity among the configurations that the fit's consensus birth order allows ([pd08](#pd08): every named parent born before the child; equal ranks in the run's index convention), and the rule repeats until no cycle remains. Every cycle holds a child not yet restricted (the restricted children's parents precede them in one total order), so each round restricts at least one more child and the result is acyclic. No greedy search or tie-conflict peeling remains. The restricted children are reported (`order_restricted`), and resampled fits count how often the restriction was needed.

Implementation: [science/pedigree/selection.py](../../haplotype_reconstruction/science/pedigree/selection.py), [science/pedigree/graph.py](../../haplotype_reconstruction/science/pedigree/graph.py).

Parameters by name: none (the greedy repair's pass budget is removed).

Cost and scope: O(N + edges) per round, at most N rounds.

<a id="pd15"></a>
## pd15 Informative units

For each material unit, apply the abstaining winner rule to the child's own parent-count state evidence there. A unit is informative when any state has a unique winner; it need not agree with the genome-wide state or configuration. Count the informative units (each counts one) and report their working Morgans; apply the later release threshold to the count without a tie band. The unit winners are counted in their own tie scope (`pedigree.informative_unit`).

Implementation: [science/pedigree/decision.py](../../haplotype_reconstruction/science/pedigree/decision.py).

Parameters by name: `minimum_informative_units`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(H A). These terms describe the unit's work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd16"></a>
## pd16 Unit bootstrap and LOBO resampling

Draw all unit bootstrap multiplicities first from the named fixed stream, then coalesce identical vectors in lexicographic order. Schedule the leave-one-unit-out (LOBO) fits first, each read from the full totals minus the left-out unit, and bootstrap fits by the declared stable sparsity order. Accumulate integer selection counts with each vector's multiplicity; a failure stops the stage. Scheduling cannot change support fractions. The stage groups consecutive planned fits into batches by estimated alternative-row scans, with a work ceiling and a target of two waves per planned worker when the fit count allows. Each process attaches the read-only inputs once per batch and evaluates its fits serially. The gather restores the complete original plan before reducing integer counts; batching neither redraws multiplicities nor changes denominators. The decision's full-data fit reads the same fit inputs (after the direction model's neutral fit) and nothing of the resampled fits, nor they of it, so it runs as one more single-core task beside the batches and the gather joins it to the counts; each fit's birth-order chain draws from its own keyed stream, so this placement cannot change any result.

Implementation: [stages/pedigree/execution.py](../../haplotype_reconstruction/stages/pedigree/execution.py), [science/pedigree/resampling.py](../../haplotype_reconstruction/science/pedigree/resampling.py).

Parameters by name: `bootstrap_replicates`, `bootstrap_seed`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(H A + H N² (PD07) + (H + R)(birth-order fit, [pd08](#pd08)) + graph). These terms describe the unit's work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd17"></a>
## pd17 Material reach and the material statement

The reach record states U, the resampled units and the cut values of the [material regimes](#material-units): whether the pedigree is assessed (U >= `assessable_morgans`) and which material regime applies. The precheck refuses fewer than three samples only. Before a genome-wide run the command line warns when the configured working map of the analysed contigs (their configured lengths on the run map) lies below a cut; the informative material is measured after painting and is at most that. Reach is a material statement, not a released pedigree call.

Implementation: [science/pedigree/regimes.py](../../haplotype_reconstruction/science/pedigree/regimes.py), [science/pedigree/run.py](../../haplotype_reconstruction/science/pedigree/run.py).

Parameters by name: `assessable_morgans`, `standard_morgans`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(B) over the prepared layouts. These terms describe the unit's work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd18"></a>
## pd18 State and exact-configuration release

Test state support and informative units first. Require at least one identified named parent for M1 and M2.
Test parent stability and orientation separately. Exact configurations also require local and graph agreement
and configuration support. All fraction thresholds are inclusive. The status distinguishes eligibility,
no stable parent, insufficient state support, graph conflict, unresolved orientation and unresolved identity.

Implementation: [science/pedigree/release.py](../../haplotype_reconstruction/science/pedigree/release.py).

Parameters by name: `thresholds`, `low_bootstrap`, `low_leave_one_out`, `minimum_informative_units`, `orientation_reversal_probability`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd19"></a>
## pd19 Complete (full-data acyclic) view

Publish the complete acyclic best-guess view from graph rows, retaining the order-restriction ([pd13](#pd13)), displacement and unresolved-state reasons. A displaced row is not release eligible merely because it is acyclic. The complete view is not a release and remains unchanged by the sibling guard.

Implementation: [science/pedigree/release.py](../../haplotype_reconstruction/science/pedigree/release.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd20"></a>
## pd20 Marginal (partial) edges

Start with exact released configurations. For other children without graph conflict and with sufficient informative units, retain a slot only when local and graph parents agree and both sets of parent supports pass. Require resolved orientation to release the edge, otherwise record orientation withholding. The state itself need not have passed release cutoffs. Increase the minimum parent count from retained edges without lowering its unresolved maximum.

Implementation: [science/pedigree/release.py](../../haplotype_reconstruction/science/pedigree/release.py).

Parameters by name: `minimum_informative_units`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd21"></a>
## pd21 Pedigree candidate sets

For a resolved parent state, cover `support_set_coverage` of the empirical bootstrap configuration-support mass within the called state (`resampling.bootstrap.local_configuration`) in named tie-class order, accumulating raw bootstrap counts (`cumulative_counts / total_counts >= support_set_coverage`) to avoid rounded-frequency drift and completing the cut tie class (falling back to finite full-data `decision_scores` softmax only when bootstrap counts in that state are all zero). Wide classes retain value ordering; ordinary classes use the declared content convention. Convert configurations to sides only when their structure permits it (aligning a single covering M2 pair to `local_row` slots and factorising multi-pair sets sharing one common parent) and name singleton sides through parent support and orientation. Exact released configurations always populate their released `Parent1`/`Parent2` from the exact called row even when the 95% bootstrap candidate set spans multiple rows. For non-exact calls with retained marginal edges, marginal overrides replace supported slots (clearing any duplicate parent from the opposite slot) without inventing a complete configuration, and count-release overrides apply to typed views. Candidate sets retain ambiguity and are not extra released edges.

Implementation: [science/pedigree/release.py](../../haplotype_reconstruction/science/pedigree/release.py).

Parameters by name: `support_set_coverage`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(rows log rows); O(A log A). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd22"></a>
## pd22 Full-marker count release (boundary unit; file outside area list)

Score every candidate of unresolved/count-only pedigree targets. The family-wise level `alpha` is `RELEASE_ERROR`.
Exclude a candidate only when its score is certifiable and reaches the threshold. Reject threshold-straddling intervals on certifiable dyads. Remove compatible reverse directions already supported by nonwithheld outgoing edges. Release a count only with complete evidence, sufficient units, no graph conflict, at most one survivor, agreement among survivors/supported/complete parents and no guard-withheld dependency. Keep resampling fractions unchanged and label the distinct exclusion-based release evidence.

Implementation: [science/pedigree/count.py](../../haplotype_reconstruction/science/pedigree/count.py), [science/pedigree/run.py](../../haplotype_reconstruction/science/pedigree/run.py), [science/pedigree/exclusion.py](../../haplotype_reconstruction/science/pedigree/exclusion.py).

Parameters by name: `alpha`, `minimum_informative_units`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(targets × N); O(D L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd23"></a>
## pd23 Sibling-as-parent guard (fixed point and application)

Test every pre-guard released edge p → c using the painting relationship evidence in [PD28](#pd28).
The guard has no parameter group of its own; its numerical settings are the relationship parameters in PD28.
Use every member of c's relatedness family except c and p, removing a member linked by a released parent
edge to c or another member. Relatedness support sets the witness's prior price; it does not filter membership.
There is no minimum family size or different-parent cleaning rule.

For each sequence let d be its FEASIBLE log likelihood minus the largest of its four process log likelihoods,
including FEASIBLE itself, after summing each process over configured contigs: a clipped margin, at most 0. The pair
margin is m = d(c,p).
For witness w, d_par = d(w,p) and d_sib = d(c,p,w). Its full-sib prior pi is the run's witness prior (below) at
s_w, the smaller relatedness support of c and w (unknown support reads as 0).
The price is c_w = max(0, log(pi/(1−pi))): 0 for a share of at most 1/2, and finite, since every share is below 1
(below). First check each witness against the family itself: with at least one other witness, d_fam(w) is the median of the clipped margins
d(c,w,w′) over its current check partners. The child's ring is all other
relatedness-family members in sorted identifier order, cyclically. Select the next `sibship_check_partners` after w
on that fixed ring, then keep only the edge's current witnesses; do not refill the window after filtering. With no
retained partner, the witness is not checked. At most P+2 family members give exactly the all-partner check. For an even count use the mean of
the two middle values. If d_fam(w) < −c_w, set the witness aside under both hypotheses, contribute zero and count
it in `set_aside`. The comparison is strict: a check exactly at −c_w keeps the witness. A single witness has no family
check. Otherwise the contribution is `v_w = max(d_par, −c_w) − max(d_sib, −c_w)`. Either hypothesis can set a witness
aside at its prior penalty: a witness with both d_par and d_sib at or below −c_w contributes zero and is also counted
in `set_aside`.

The zero price is a policy, stated here literally. At c_w = 0 the PD23 score of a witness is suppressed: v_w =
max(d_par, 0) − max(d_sib, 0) = 0 for every witness, since both margins are at most 0. A witness with d_fam < 0 is set
aside by the family check; a witness with d_fam = 0 (no clipped evidence against it, including one whose trios give
exact signed zeros) passes the family check and is counted in `set_aside` only by the second condition (both margins
at or below 0). It stays a witness of the transmission vote ([PD29](#pd29)), which applies the family check alone.

The final score is `Lambda = m + sum(v_w)`, in nats. This sum combines profile likelihood ratios of separate
sequences; witnesses share c and p and are dependent. It has no posterior-odds interpretation. The
`withholding_score` uses `RELEASE_LOG_ODDS` (ln 999). The former cutoff of ln 1000 was calibrated on known-truth
designs including three-quarter siblings.

Withhold below `−withholding_score`. A retained edge has `family` evidence above the positive score threshold,
and `pair_only` evidence otherwise. An edge without witnesses and with zero pair margin is `untested`;
a nonzero pair margin is tested even without a family. A single witness cannot withhold while the pair margin is
above `−(withholding_score − c_w)`; several witnesses can.

**The witness prior.** pi is estimated in every guard pass from that pass's family checks; nothing in it is fitted
on known truth. Each (child, witness) pair with at least one current check partner in some edge is one checked pair.
Its signed margin y is the median, over the union of its partners in those edges, of the signed (unclipped) margins
FEASIBLE minus the best of FS-like, D2-like and NEVER for (c, w, w′) after summing contigs. This differs from the
edge's family check d_fam, the median of the clipped margins over the edge's own partners: two partners at +24 and −2
nats give y = +11 for the prior and d_fam = −1 for the check. Its support is s_w; a signed margin of exactly 0 carries
no evidence and is left out. Read as the log likelihood ratio of "w is a full sib of c" against "w is not" (a working
proxy: the median against the best alternative process, with a trio entering several pairs), the pair is a full sib
with posterior r = sigmoid(y + logit pi); the fitted shares and expected passes carry that qualification. pi is a
non-decreasing step function of support
([science/pedigree/sibship.py](../../haplotype_reconstruction/science/pedigree/sibship.py)):

- its blocks are the level sets of the isotonic (pool-adjacent-violators) regression of the checks' signs (y > 0) on
  support, equal supports pooled first;
- within a block, pi is the fixed point pi = (sum r_i + 1) / (n + 2): the expectation-maximisation fixed point of the
  two-class mixture under the rule of succession (the posterior mode under a Beta(2, 2) prior, so a block of n
  checks lies in [1/(n + 2), (n + 1)/(n + 2)] and the price stays finite);
- adjacent blocks whose shares then decrease are pooled and refitted, so pi never decreases with support.

A block applies from its lowest support up to the next block's (the first block also below it). Where blocks exist
the prior is a run-level share, not each witness's own posterior, which would remove the cap on a witness's vote. The
guard record keeps the final pass's blocks (support range, checked pairs, expected passes, share), published in the
pedigree summary's `sibling_guard`. The fit uses the target family's own checks too (empirical Bayes), and its
blocks are specific to the retained edges of each pass, so a withdrawal can move the prices of a later pass.

**No nonzero signed check.** When the run has no checked pair, or every checked pair's signed median is exactly 0,
there is no block, and the witness's share comes from its relatedness support s_w, the smaller of c's and w's
`member_support` ([relatedness](relatedness.md)). That support is the Morgan-weighted share of the relatedness
stage's U support units (`support_units`, consecutive 1-Morgan pieces of the family sites' working map) on which the
family is the sample's best placement: a frequency, not a posterior probability of membership. It enters through the
rule of succession the blocks use, with s_w U a weighted pseudo-count of placing units out of U:

pi = (s_w U + 1) / (U + 2),

a working prior in [1/(U + 2), (U + 1)/(U + 2)]. The price is 0 at or below a support of 1/2 and at most ln(U + 1),
reached at a support of 1, so the vote stays capped as for a block of U checks; with no support units (U = 0) the
share is 1/2 and the price 0. Against the 4.32 benchmark it is conservative: the witnesses' full-sib share was at
least 0.987 in every support band.

The cap ln(U + 1) on one witness's vote is a chosen policy: placement in the relatedness family and full-sib identity
are different events, so the support is a working stand-in, and the price stays within the range a block of U checks
could reach rather than a constant fitted on known truth (as in 4.17). U counts the occupied support units, including
any of zero working length. It limits the lone-witness safeguard where the run supplies no check. In a constructed case with a pair margin
of −5 nats and one unchecked witness at support 0.9 with d_par = −4 and d_sib = 0, a single witness withholds only
when its price exceeds `withholding_score` − 5 = 1.91 nats (a share above 0.871, at support 0.9 U ≥ 26): with U = 15,
as on most simulated 4.32 designs, the price is 1.76 and the edge is kept at −6.76, 0.149 nats short; with U = 42, as
on TroMau, the price is 2.01 and it is withheld at −7.01; at support 1 it is withheld for U = 15 too (price ln 16 =
2.77, −7.77). A price of 0 kept it at −5. In the replays of the simulated designs every hypothetical full- or half-sib-as-parent
candidate (6,558) was withheld by its pair margin alone (median −400 to −1,000 nats; the closest −8.3), so on those
designs the witness term would decide only near the pair-margin boundary.

The support is used only when the run supplies no check. Where blocks exist they replace it at every support, also
where a block's share is at most 1/2 (price 0): the run's own checks then say that witnesses at that support are not
reliably full sibs, which must be able to lower the price. A witness in such a block, alone or with set-aside
partners, therefore has no PD23 vote; this reduced protection is deliberate.

It replaces the 4.17 calibration (shares 0.67, 0.96 and 0.99 in support bands cut at 0.5 and 0.75, fitted on known
truth). On the 4.32 benchmark the witnesses' full-sib shares by those bands were 0.987, 0.993 and 1.000 (8,470
occurrences), far from the calibration. Validation on the 31 simulated 4.32 runs (lab433
`opus_priors`, `opus_impl3`):

- the family check passes 0 of 30 checked non-sibs and 8,253 of 8,303 full sibs;
- the estimate is one block at 0.973-0.998 on most designs (prices 3.6-6.1 nats) and two blocks at 0.76-0.99 on
  famhsd and d3p_f1e3. On the contaminated long-read design (adq), six blocks at 0.22-0.94 are conservative against
  the truth (0.96). bc8 and bc82 have no checked pair, so each witness is priced by the rule of succession on its
  support (U = 15): 5 of bc8's 15 witness slots above 0, at most 0.94 nats, and 4 of bc82's 12, at most 0.33 (the
  4.17 bands priced them at 0.71-3.18 nats), with no score below 0; bc83 has four failing checks (one block, 0.17,
  price 0);
- no guard decision changed on the 25 runs with a guard (2,450 pre-guard edges, none withheld before or after);
- all 6,558 hypothetical full- and half-sib-as-parent edges stay withheld, on their pair margins alone;
- the transmission vote's witnesses ([PD29](#pd29)) pass the same check at the same prices. They change only on adq,
  where the lower prices set aside true sibs whose own checks fail under contamination: of 9 true edges, 5 lose the
  test (untested) and 4 keep two or three witnesses and stay kept. No decision changed among the recomputed tests,
  but the vote's coverage fell there (34 to 29 tested edges).

On TroMau, support carries information: two blocks, 0.27 for supports 0.05-0.71 (price 0) and 0.98 from 0.95 (price
4.14), where the 4.17 bands priced 0.71 below support 0.5 and 3.18 below 0.75. None of its 68 edges is withheld
either way.

The sibling-guard table reports final witnesses, set-aside/against/supporting counts,
pair/family/total score, final evidence call, irreversible call, withdrawal iteration and pair/family basis.
A witness is against below −1 nat and supporting above +1 nat. Set-aside counts include a contradicted family
check or both hypothesis margins at or below minus its price. Withholding basis is `pair` when the pair margin
alone crosses the negative threshold, otherwise
`family`; a retained edge has `none`.

Recompute all original edges against the retained edge set until no more withdrawals, in at most E+1 passes.
The retained edges then receive the family transmission vote of [PD29](#pd29) once.
Withdrawals are irreversible; a prior withdrawal can remain an abstention under final premises, recorded by its
separate evidence call and first-withdrawal basis. Freeze requests for every original family member, including
linked members that can return after a premise is withdrawn. Request dyads (w,p), trios (c,p,w) and the bounded
ring trios (c,w,w′), in addition to the focal pair (c,p), for every original family member other than c and p.
Trio requests are unordered and deduplicated across every role. There are at most (f−1)P ring trios per child and
O(f²P) sequences per family.
Accumulate witnesses in sorted identifier order. Sum process log likelihoods in component order, then contigs
in configured order, before taking any maximum. All withdrawals in a pass use one snapshot of retained edges. Score each requested dyad and trio once.
Run count release with the withheld set, re-slot, then verify identical edge and withheld sets. Filter withdrawn
edges without renumbering remaining slots. Guarded views clear calls while retaining candidate lists; complete and
diagnostic views stay pre-guard. The four released relationship tables gain `relationship_basis`; a row with
multiple released parents is `family` only if every one has family evidence, otherwise `pair_only`, and is empty
when no parent is released. Existing guard-withheld status texts are retained.

Implementation: [science/pedigree/guard.py](../../haplotype_reconstruction/science/pedigree/guard.py).

Parameters by name: `withholding_score`, `sibship_check_partners`. Values and rationale are in the
[generated parameter reference](../reference/parameters.md).

Cost and scope: linked cleaning uses retained-edge adjacency; ring checks take O(E · f · P) per pass.
Chromosome evidence is scored once, including members that can return in later passes.

<a id="pd24"></a>
## pd24 Released parent order and ParentEdges

Rank released parent pairs by descending observed-site counts in configured-contig order, reading only until all pairs are distinguished, then by sample name. Apply the explicit slot convention; a single parent starts in the first slot, while later guard filtering preserves a surviving second slot. Order edges child-major then slot. Bind both the exact conditioning digest and the product derivation identity. Slots carry no sex or biological parent-order meaning.

Implementation: [science/pedigree/api.py](../../haplotype_reconstruction/science/pedigree/api.py), [science/pedigree/slots.py](../../haplotype_reconstruction/science/pedigree/slots.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N log N). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd25"></a>
## pd25 Report tables and published views

Construct typed report views after the declared release, slot and guard steps. Distinguish the final released count-consistent state call from pre-release state support. Keep diagnostic alternatives in internal row order, exact exclusion values separate from interval endpoints, and unresolved scalar values missing. Format tuples, names and ParentSlotBasis only in outputs. Reports cannot feed a new decision.

`painted_junctions_per_morgan` is the sample's minimum painted founder switches, summed over scored chromosomes, divided by twice its callable painted map length. For chromosome c, callable length is `working_morgans[c] * callable_bins[c,n] / (2 * total_bins[c])` (zero when `total_bins[c]` is zero); the rate is per homologue per Morgan of the configured working map. Working length sums the Haldane distances `-0.5 * log(1 - 2 * theta)` of the actual selector transitions over scored components and bin boundaries (PS04). It includes the configured fallback rate even when that rate is not declared measured, and is distinct from the measured exposure used by pedigree gates. Zero callable length gives NaN. The number is reported only and never enters a gate, release rule or parent-call decision.

Values of a few per Morgan reflect the crossovers of the cross's generations: in simulations of supported designs the cohort median is between 0 and 2.6 per Morgan and single samples reach about 7. Values far above that, such as 25–46 in a real cohort with many unrelated founders, indicate fragmented paintings; parent calls based on those paintings are not reliable. These ranges describe interpretation, not decision thresholds. The rate depends on the configured map and scales inversely with its length: doubling a configured recombination rate doubles the denominator and halves this number. An erroneous configured rate therefore rescales the diagnostic.

Implementation: [outputs/reports/pedigree.py](../../haplotype_reconstruction/outputs/reports/pedigree.py), [science/pedigree/views.py](../../haplotype_reconstruction/science/pedigree/views.py).

Parameters by name: `report_edge_coverage`, `report_pair_explainability`, `support_set_coverage`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(A + N·columns); O(A log A). The report-only junction rate adds O(C N) arithmetic and O(N) temporary storage. These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd26"></a>
## pd26 Relative-proxy contrasts

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Evaluate relative-proxy contrasts for the specified comparison configurations and publish them as diagnostics. Preserve pre-guard view labels, including edges subsequently withheld. No release rule, parent edge or count decision reads this table; a favourable proxy contrast is not a pedigree assertion.

Implementation: [stages/pedigree/relatives.py](../../haplotype_reconstruction/stages/pedigree/relatives.py), [science/pedigree/relatives.py](../../haplotype_reconstruction/science/pedigree/relatives.py).

Parameters by name: `mismatch_probability`, `scoring`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(B · S² · m); O(K²). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="pd27"></a>
## pd27 Stage orchestration, records, identities and consistency checks

Validate samples and informative-contig reach, then prepare, screen, rank and score before full decision/resampling. Build count-exclusion and relationship requests, score them per contig, solve the guard, perform count release, orient slots and construct the typed product. Recheck edge/withheld consistency and reject a count resting on a withheld direction. Publish only under the checked identity; execution and formatting stay outside the pure decision steps.

Implementation: [contracts/pedigree.py](../../haplotype_reconstruction/contracts/pedigree.py), [science/pedigree/run.py](../../haplotype_reconstruction/science/pedigree/run.py), [stages/pedigree/decision.py](../../haplotype_reconstruction/stages/pedigree/decision.py), [stages/pedigree/records.py](../../haplotype_reconstruction/stages/pedigree/records.py), [stages/graph.py](../../haplotype_reconstruction/stages/graph.py), [interface/run.py](../../haplotype_reconstruction/interface/run.py).

Parameters by name: `reverse_conventions`, `preparation`, `scoring`, `panel`, `exposure`, `direction`, `selection`, `resampling`, `release`, `exclusion`, `relationship`. Values and provenance are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Sum of preparation, scoring, decision, resampling, exclusion and report-view work; independent contig/fit tasks are placed by key.

<a id="pd28"></a>
## pd28 Painting relationship observations, processes and chance laws

Rebuild the minimum-switch schedules exactly as [PS19](#ps19). Each sample has two bin-local classes and a mask
requiring both painted labels. Class numbers compare samples within a bin only. The pair observation is zero
when either class of one sample matches either class of the other, and one otherwise. The trio observation is zero
if two latent parents, each carrying at most two classes with repeats allowed, can explain all three unordered
genotypes as full siblings; otherwise it is one. More than four distinct classes among the six is infeasible.
An observation needing an unknown label is skipped.

The model is defined on the grid of known bins. The chance chain conditions on the previous known observation
of that component, and the state chain uses the summed Haldane distance between consecutive known bins. This is
the observation-grid model rather than a marginalisation of latent emissions at unknown bins.

The distance of prepared selector boundary theta is `−0.5 log(1−2 theta)` Morgans. Distances add through skipped
bins; there is no extra switch floor in this evidence. Each component starts independently in the stationary law
of a continuous-time S/N process. With R = lambda_in + lambda_out and pi_N = lambda_in/R, a known-bin gap g gives
`P(S→N) = pi_N (1−exp(−R g))` and `P(N→S) = (1−pi_N) (1−exp(−R g))`.
S emits one with probability `e * (1−q_t)` and zero with the complementary probability, e the unit's isolated error
min(1/2, max(floor, sum of the members' u)): the floor is the run's own pair allowance for a pair unit
([label allowances](#label-allowances), 4.35) and `isolated_error` for a trio unit (and for every unit of a run that
links no pair); an isolated
painting error can show infeasibility only where the chance law permits it. N emits a cohort chance chain with first-bin P(0)=q_t,
`P(1|previous 1)=s`, and `P(1|previous 0)=min(1−1e−6,(1−q_t)(1−s)/q_t)`.
Use a scaled forward sum and accumulate natural log likelihoods. The four processes, in stored order, are
FEASIBLE (`failure_region_rate`, `1/failure_region_length`), FS-like (4/3,4), D2-like (2,2), and NEVER (always N).
Rates are per Morgan; the failure length is in Morgans. The FEASIBLE process is the run's shared painting-failure process (`FAILURE_RATE`, `FAILURE_LENGTH`; [the unexplained copy](observation.md#ux01)), the one the family phase reads for its not-a-copy state. FS-like and D2-like rates match the occupancy and mean
flux of the biological processes, not their tract-length laws. With bin-specific q_t the chance chain is not
stationary at q_t; q_t supplies its first-bin law and the specified conditional transition. Independent components and contigs contribute additively
before the process comparison in [PD23](#pd23).

Estimate chance laws separately for each component from the entire cohort. Clip both persistence estimates to
[0.01,0.99]. If f_a is the frequency of class a
among homologues of samples with both labels known, the pair chance law is
`q_t = 1 − sum_ab f_a f_b (1−f_a−[a!=b]f_b)^2`, clipped to [1e−9,1−1e−9].
This pair chance law describes two independent genotypes drawn from the cohort class frequencies. In 15 of 16
validation cases it is 0.002–0.046 below the cohort's empirical pair sharing. The trio chance law is the empirical
feasibility of relationship-blind cohort triples.
Pair persistence pools reversible (chromosome-mirror-symmetric) transition events across active adjacent bins with strictly positive genetic distance ($\Delta M > 2 \times$ `SELECTOR_SWITCH_FLOOR`; `_active_edges`) over all unordered sample pairs, without a requested-pair filter, counting both directions on each active known edge so $s = 2 n_{11} / (2 n_{11} + n_{10} + n_{01})$ (falling back to all adjacent edges only when distances are absent or every edge in the component has zero genetic distance). Excluding $\Delta M = 0$ coldspot edges prevents zero-recombination plateaus from inflating persistence $s$. Unknown bins break persistence event adjacency; component boundaries never supply events. The no-event persistence is 0.5. A bin with no known homologues uses the upper clipped chance probability.

Draw `reference_triples` triples of distinct samples per component without regard to relationships. Draw on the
sample identifiers in sorted order using the named `pedigree.relationship.reference` PCG64 stream seeded by the
pedigree bootstrap seed plus the zero-based configured contig index and the semantic component index as the
stream key. Each component has its own stream; completion order cannot select draws.
Identifiers serve as keys only. Trio phi_t is the fraction of known references with observation one;
`q_t = clip(1−phi_t, 1e−3, 1−1e−3)`. With no known references phi_t is zero. Pool reversible adjacent transition
events ($s = 2 n_{11} / (2 n_{11} + n_{10} + n_{01})$) over active ($\Delta M > 0$) edges of the reference triples for
trio persistence, again using 0.5 without active events. Store the references and both chance laws
with each component's evidence. Per-contig records bind preparation, parameters, request, axes and random seed;
completed contigs resume independently and are published under an owned relationship key. Requested observations
are scored in fixed chunks of `relationship_sequence_chunk` sequences (execution grain only). Binary sequence
workspace is O(chunk · B), with at most two such arrays during likelihood conversion; likelihood outputs remain
O(requests · 4). The all-pairs persistence estimator stores two integer vectors of length N and does not allocate
an N²-by-B observation array.

**Limits.** The pedigree stage cannot assign parents in a cross with many unrelated founders and few offspring per founder. It works from reconstructed founder haplotypes, which require many offspring per founder. In such a cross it leaves every sample without an assigned parent, including samples whose parents are sequenced.

This score combines profile likelihood ratios on scheduled paintings with the run's estimated witness priors.
Witnesses are dependent, and the score is not a posterior probability. Bin resolution, painting errors and cohort
representation affect the evidence. Feasibility alone
does not establish direction or parenthood. Relatives masked by shared founder classes without informative
sibship evidence can remain released as `pair_only`; the model reports that limit. Direction,
resampling, release rules and the genotype exclusion evidence for count release retain their own definitions.

Implementation: [science/pedigree/relationship.py](../../haplotype_reconstruction/science/pedigree/relationship.py),
[stages/pedigree/relationship.py](../../haplotype_reconstruction/stages/pedigree/relationship.py).

Parameters by name: `failure_region_rate`, `failure_region_length`, `isolated_error`, `withholding_score`,
`reference_triples`, `sibship_check_partners`, `relationship_sequence_chunk`,
`bootstrap_seed`. Values, units and rationale are in the
[generated parameter reference](../reference/parameters.md).

Cost and scope: O(B) per requested sequence and process; O(E · f · P) requested work before deduplication,
including ring sibship checks, with at most O(f²P) distinct sequences per family. Pair persistence uses
O(N² B) and reference trios O(K_ref B) per component. Sequence kernels parallelise over independent sequences.

<a id="pd29"></a>
## pd29 Family transmission test of retained parent edges

After the sibling guard's fixed point ([PD23](#pd23)), every released edge p -> c the guard retains receives one more
vote. Its family is c plus witnesses: the guard's tested members of c's relatedness family (members linked by a
retained edge to c or another member removed), minus members failing the guard's family check (the median of the
clipped trio sib-feasibility margins of (c, w, w') over w's ring partners strictly below minus w's price under the
guard's witness prior of the final pass, [PD23](#pd23); a check exactly at minus the price, such as a zero check at a
zero price, keeps the witness), minus members with a retained
parent other than p or a retained parent of c. The guard's other set-aside condition (both of its hypothesis margins
at or below the price) is not applied: it depends on p, the hypothesis under test, and it removes the witnesses whose
failure exposes a grandparent. At most `maximum_witnesses` witnesses are kept, by relatedness member support
(descending), then observed-site counts in configured contig order (descending, the [PD24](#pd24) convention), then
the witness's own family-check margins; no sample name enters (complete ties keep the guard's member order).

**Painting-verified full-sib witness discovery (`science/pedigree/witness_discovery.py`).** Edges that already reach `minimum_witnesses` from relatedness are untouched. When pre-painting relatedness fragments a full-sib family so that a retained post-guard edge `p → c` has fewer than `minimum_witnesses` surviving relatedness witnesses, the stage discovers painting-verified full-sib witnesses for `c` using only the PD28 pair and trio relationship HMMs and the existing threshold `withholding_score` (`RELEASE_LOG_ODDS`), introducing zero new tunable constants:

1. *Early candidate filtering:* consider non-self, non-adjacent samples `w ≠ c` (neither retained parent nor retained child of `c`) and exclude any sample carrying a conflicting retained parent (a retained parent outside `c`'s retained parents and the tested parent `p`) before scoring or verification, so conflicting-parent relatives cannot verify or bias witnesses.
2. *PD28 pair screen (`is_full_sib_pair`):* on contig-summed PD28 pair log likelihoods `(FEASIBLE, FS, D2, NEVER)` (reusing guard dyads), retain `w` iff `FEASIBLE < max(FS, D2, NEVER) - withholding_score` (excludes parent-offspring and identicals), `FS > NEVER + withholding_score` (excludes unrelateds), and `FS > D2` (MAP prefers full sib over second-degree relative). Rank passing candidates per child by descending full-sib margin `FS - max(D2, NEVER)` (ties broken by the declared convention), cap at `max(sibship_check_partners, maximum_witnesses)` to bound trio work on large fragmented families, and union with surviving relatedness witnesses of `c`.
3. *PD28 trio verification (`select_witnesses`):* score missing unordered trios `(c, w1, w2)` over the child's edge-eligible pool (reusing guard trios). Keep `w` iff it has at least one partner `w2 ≠ w` with signed trio margin `FEASIBLE - max(FS, D2, NEVER) > withholding_score`, then iteratively prune any member whose median clipped trio evidence `FEASIBLE - max(FEASIBLE, FS, D2, NEVER)` across surviving partners falls below `-withholding_score` (or that loses its positive partner) until fixed point, removing unchecked false relatedness fragments such as a double grandparent or half sib.
4. *Hand-off to PD29:* when an under-witnessed edge reaches at least `max(2, minimum_witnesses)` verified witnesses, they replace the incomplete relatedness fragment via `extra_witnesses` in `family_transmission.request`, ordered by observed-site counts in configured contig order (ties broken by data-derived trio support and the declared convention) and capped at `maximum_witnesses`. Discovery is strictly metadata-free, REF/ALT swap equivariant, `O(1)` per painting bin in founder count `K`, and invariant to parent slot order.

An edge that still has fewer than `minimum_witnesses` witnesses (a family with fewer than two sequenced full sibs of `c`) is `untested` and its statistic is not published: with one witness the evidence is near-pairwise and a single non-sib witness dominates it.

Three joint models of the family on the PS19 schedules, each with two latent (unsequenced) diploids whose four
homologues are founder mosaics under PD06's law (start 1/T, stay 1 - theta, change to a named other trajectory
theta / (T - 1)):

- PAR: p is a parent: p is a direct observation of latent 0 and every family child has a paternal meiotic selector
  over latent 0's homologues and a maternal selector over latent 1's (the other parent), each switching with the
  prepared selector probability theta (floored by `transmission_switch_floor`);
- REL: p is one more full sib: p and the children are children of the two latent diploids;
- UNR: p is not in the family: the children are children of the two latent diploids and p is its own best mosaic
  (grandparents, double grandparents, half sibs, avuncular and other relatives).

A member's unordered painted pair {x, y} (label 0 = x, label 1 = y) given true classes (u, v) emits the probability
of its labels' error pattern: g(x <- u, y <- v) + g(x <- v, y <- u) for x != y, the first term alone for x = y, with
g = p00 when both labels equal their true classes, p10 when only label 0 differs, p01 when only label 1 differs and
p11 when both differ. The statistic keeps no class-specific mass for a wrong label, so a wrong label's whole mass goes
to whichever class a hypothesis needs: the vote is never more decisive about a wrong label than this law, whatever the
number of local classes (spreading the mass over the K_b - 1 other classes would make each wrong label cost
ln(K_b - 1) more and erode true-parent votes at large K_b). The joint law comes from the label posterior of the
member ([the label posterior](#label-posterior), 4.36, on its scheduled homologues): v_t the probability that
label t is wrong and u that the pair is wrong. Since the pair is right exactly when both released classes are
carried, u = P(label 0 wrong or label 1 wrong) and p11 = v_0 + v_1 - u, p10 = v_0 - p11, p01 = v_1 - p11,
p00 = 1 - u. The floor stays because the posterior is overconfident: each marginal lies in [delta, 1/2], delta the
run's own label mismatch ([label allowances](#label-allowances), 4.35; `DirectionParameters.mismatch_probability`,
0.01, for a run that links no pair: PD06's convention), p11 is clipped to what the marginals allow, and every error
pattern is at least its independence value at the floor (p10, p01 >= delta (1 - delta), p11 >= delta^2), p00 being the
remainder. No pattern is zero, so every emission is positive: a hypothesis needing a wrong label is penalised, never
excluded. Without label errors the law is (1 - delta)^2, delta (1 - delta), delta (1 - delta), delta^2. The per-bin
posterior marginals enter every bin as emissions; their dependence along the chain is not modelled. Bins without both
labels emit 1. A witness may instead be a half child of latent 0 or of latent
1 (one homologue through a meiotic selector over that diploid's homologues, the other a free founder mosaic under
the same law, summed), a direct observation of a latent diploid (a sequenced parent of the family; under PAR only
latent 1) or an outsider explained by its own mosaic, each at log prior ln(rho_u), a child at ln(1 - 5 rho_u); c is
always a child. Under PAR the direct observation of latent 0 is excluded (latent 0 is p), so the roles PAR allows
carry 4 rho_u + (1 - 5 rho_u) = 1 - rho_u: the weights are common to the three models, the excluded role having zero
likelihood, and are not renormalised within PAR. Roles are refitted in each segment. The role prior has no number of
its own: it is derived from the segment's length and the declared failure law. Under a working prior, eps(L_u) is the
mass of the five escape (non-child) roles, rho_u = eps(L_u) / 5 each, with eps(L_u) the [PD28](#pd28)
painting-failure probability of the segment's length (the same eps that caps the segment's log odds below): a true
full sib's segment would take a non-child role only through a painting failure, spread evenly over the five non-child
explanations, so the child role keeps 1 - eps. It is a prior, not a failure detector: the fit chooses a non-child role
whenever that explains a witness's segment better by more than the log-prior difference, with or without an actual
painting failure. The weights are computed in log space from the failure law, ln(1 - 5 rho_u) = ln(1 - eps) = -a and
ln eps = ln(-expm1(-a)) with a = ln(1 + lambda l) + lambda L_u (lambda the failure rate, l the mean failure length),
so they stay finite where eps itself rounds to 0 or 1, within the representable range of lambda L_u. The relationship parameters require the stationary failure
probability lambda l / (1 + lambda l) to lie strictly inside (0, 1) in floating point, which keeps eps(L) above 0 for
every segment length; at a rate whose eps(L) rounds to 1 (lambda L far above 1), the segment's robust vote is 0. For a
1-Morgan segment eps = 0.182 and rho = 0.0363 (0.0098 at 0.25 Morgans, 0.0443 at 1.25). The role prior alone thus
charges at most ln((1 - 5 rho) / rho) per segment for a witness that is not a full sib: 3.11 nats at 1 Morgan. That
bounds the prior only: the decision rests on l_PAR - l_ALT, to which several contaminating witnesses contribute
together. The former constant 0.01 (4.55 nats) was fixed before the 4.19 held-out runs. Refitted on 22 simulated 4.32
runs (1,614 tested edges, segments of 0.59-1.13 Morgans, rho 0.022-0.041), no decision changed against 0.01 or against
0.0363 for every segment; both double grandparents stay withheld (-19.2 and -12.6 nats), the weakest true edge scores
10.4 (12.6 at 0.01). A per-run estimate of the role shares was tried and rejected: its classification EM drifts down
20-50 % per iteration without settling, at two to four times the test's cost. On these matched replays the statistic
was insensitive to the role prior: 89.8 % of 20,952 segment differences d_u on the 4.32 benchmark exceed 4 nats in
magnitude, where the robust log odds is already near its 2.30-nat cap (2.14 at 4 nats). That saturation describes the
response of differences that are already large; it leaves open a change in which alternative (REL or UNR) is chosen
and edges near the threshold.

**Half children, and why roles stay per segment.** Without the half-child role, a half sib of c through the other
parent is a full child under UNR in every segment, its foreign homologue absorbed by the spare homologue of UNR's free
latent parent (a chimeric parent), while PAR, whose latent 0 is p's two homologues, cannot explain it at all: about 30
nats per segment against a correct edge whose family holds no full sib of c. The half-child role gives PAR a
comparably cheap explanation of one such half sib. It reduces the chimera but does not stop it: UNR's spare homologue
is shared by every witness that inherited the same homologue of the other parent's other mate, while each half child
pays its own role prior and its own foreign mosaic. A shared second mate for such witnesses was tried and rejected: on
the 4.19 harness it never rescued a correct edge, withheld two more correct edges outside the assessable material and
let six released relatives (half sibs in large sib-rich families) escape, because PAR could then call all of a
child's full sibs half sibs from one mate for a single prior. Roles fixed for the whole genome were tried and
rejected too: chosen by the summed likelihood, a single segment with a painting failure decides every witness's role
genome-wide; chosen with PD06's per-unit robustness, a wrong role passes as capped unit failures when the segments are
few. Per-segment roles keep the statistic's per-unit robustness.

Each painting component is cut into consecutive segments of `unit_morgans` working Morgans (a final piece shorter
than `tail_morgans` joins the previous one; a unit that receives no bin, behind one bin step longer than a unit,
joins the unit before it); each segment is fitted independently. The profile log likelihood of a model maximises
over the latent paths and the witness roles and sums each child's selectors exactly: MAP-EM (exact selector
posteriors; Viterbi over ordered homologue pairs of one diploid with the others fixed, O(T^2) per bin by row and
column maxima), exact homologue-label flip moves (the gain of swapping one diploid's labels after any boundary, from
the pairwise posteriors of its children and half children), role updates, adopt moves (a witness becomes a latent
diploid initialised at its own mosaic, or a half child of either latent diploid), starts seeded at members' own mosaics, `random_starts` block perturbations per round
drawn from the named `pedigree.family_transmission.starts` stream keyed by a digest of the segment's data, and
cross-initialisation of every model from every other model's best paths for up to `start_rounds` rounds. Every step
is monotone; the optimum is local, not certified. Segment fits and independent search starts can use the live CPU
budget as their peers finish. Each segment is searched twice, with the witnesses ordered by a
digest of their painted classes and in the reverse order, and each model keeps the better value; the value then
depends neither on the order in which witnesses are supplied nor on sample names (witnesses with identical data are
interchangeable).

With d_u = l_PAR,u - l_ALT,u, ALT the better of REL and UNR summed over the edge's segments, the statistic is the
sum of PD06's robust per-unit log odds of d_u with the PD28 painting-failure probability of the segment's length
(0.182 and a cap of 2.30 nats for 1 Morgan; shorter segments have larger caps). The edge is withheld when the
statistic is below -`withholding_score` (the guard's: `RELEASE_LOG_ODDS` = ln 999). A withheld edge has the guard's consequences (calls
of the child unresolved in released calls, count bounds [survivors, 2]); its vote is `call = withheld`,
`withholding_basis = transmission`, `withdrawal_iteration` one more than the guard's passes. The vote runs once:
the guard's cleaning is not recomputed after it, and no fixed point is sought. The sibling-guard table publishes
`transmission_call` (kept, withheld, untested; empty on guard-withheld edges), the witness and segment counts, the
statistic and the alternative.

Scope and limits:

- The test acts only where the child has at least two retained witnesses (from relatedness or painting-verified full-sib witness discovery), which in practice requires at least two sequenced full sibs of `c` in the cohort; it cannot reach a relative released as the parent of a child without two sequenced full sibs (two-child families, parent-free half sibs, or a zero-IBD0 double grandchild with fewer than two sequenced full sibs, which remains pairwise unidentifiable from an inbred parent under diploid evidence alone), nor separate relatives whose paintings are identical by state over the whole family.
- The gain inside the pipeline is unproven: in the 4.19 validation, a clean-gain set of 24 sib-rich simulations
  released no relative for the test to withhold, and the K = 30 run was not assessable. The evidence is the
  harness's released relatives and true relatives scored as candidate parents.
- Power is lower in families of three children whose witnesses include a half sib, and for double grandparents,
  because PAR can explain a witness that did not receive p's homologue as a half child. In simulated three-child
  families (10 one-Morgan segments, 40 replicates; six founder trajectories painted as four classes), the relatives
  withheld were, against the form without the half-child role: a grandparent with one full-sib and one half-sib
  witness 48 % (68 %), with two half-sib witnesses 60 % (80 %), with two full-sib witnesses 72 % (82 %), a double
  grandparent 32 % (52 %); with distinct classes 82 % (95 %), 88 % (90 %), 98 % (98 %) and 65 % (78 %). Larger
  families keep their power (a grandparent with four full-sib witnesses 100 %).
- A residual chimera remains for correct edges whose families hold no full sib of c. In the simulations above, c plus
  four half sibs from one other mate was withheld in 30-62 % of replicates at 6-20 segments (without the half-child
  role 42-95 %), c with its other parent and two half sibs through it in 0-35 %, two half sibs in 0-10 %. On the 4.19
  harness the configuration is rare: of 46,923 tested correct instances, 123 had no full-sib witness, 10 had at least
  two half sibs through the other parent (2 from one mate) and none was withheld; a correct edge with c's parent and
  one half sib as witnesses, just outside the assessable material (4.96 M), scores -9.5.
- The result depends on the search: the optimum is local, and before the two searches another start stream moved
  harness statistics by several nats near the threshold (-6.4 against -9.5 for the edge above); the two searches
  remove the dependence on witness order and names, not on the starts.
- The half child's foreign homologue is summed while latent homologues are maximised, so a half child is cheaper than
  an equivalent latent path; this is what lets PAR match the chimera for one witness.
- The statistic is not a posterior probability.

Implementation: [science/pedigree/family_transmission.py](../../haplotype_reconstruction/science/pedigree/family_transmission.py),
[science/pedigree/witness_discovery.py](../../haplotype_reconstruction/science/pedigree/witness_discovery.py),
[stages/pedigree/family_transmission.py](../../haplotype_reconstruction/stages/pedigree/family_transmission.py),
[science/pedigree/run.py](../../haplotype_reconstruction/science/pedigree/run.py).

Parameters by name: `minimum_witnesses`, `maximum_witnesses`, `maximum_iterations`, `start_rounds`,
`random_starts`, `mismatch_probability`, `transmission_switch_floor`, `failure_region_rate`, `failure_region_length`,
`withholding_score`, `sibship_check_partners`, `unit_morgans`, `tail_morgans`. Values and rationale are in the
[generated parameter reference](../reference/parameters.md).

Cost and scope: per tested edge and segment of B_s bins with k children and T trajectories, O(R I B_s k T^2) for R
fits of I EM iterations, with O(k) adopt fits each, so the cost is quadratic in the capped witness count, and two
searches per segment; witnesses are capped, so the per-edge cost is bounded independently of family size. Per-contig
work runs as independent tasks after the guard's fixed point and is not checkpointed.

<!-- named mechanism anchors -->


## Named mechanisms

<a id="birth-order-layer"></a>

**Birth-order layer:** see [PD08](#pd08).

<a id="birth-order-prior"></a>

**Birth-order prior:** see [PD08](#pd08).

<a id="joint-read"></a>

**Joint read:** see [PD13](#pd13).

<a id="candidate-panel"></a>

**Candidate panel:** see [PS15](#ps15).

<a id="child-forward-model"></a>

**Child forward model:** see [PS10](#ps10).

<a id="unit-resampling-mechanism"></a>

**Unit resampling:** see [PD16](#pd16).

<a id="configuration-likelihoods-and-the-exposure-gate"></a>

**Configuration likelihoods and the exposure gate:** see [PD04](#pd04).

<a id="exposure-and-junction-counts"></a>

**Exposure and junction counts:** see [PS17](#ps17).

<a id="full-marker-mendelian-exclusion-of-m0-and-m1-counts"></a>

**Full marker mendelian exclusion of m0 and m1 counts:** see [PD22](#pd22).

<a id="inputs-and-outputs"></a>

**Inputs and outputs:** see [PD02](#pd02).

<a id="marginal-state-then-identity"></a>

**Marginal state then identity:** see [PD12](#pd12).

<a id="one-weighted-fit"></a>

**One weighted fit:** see [PD04](#pd04).

<a id="parallel-structure"></a>

**Parallel structure:** see [PD27](#pd27).

<a id="parent-candidates"></a>

**Parent candidates:** see [PS01](#ps01).

<a id="preparation-markers-and-source-factors"></a>

**Preparation markers and source factors:** see [PS02](#ps02).

<a id="products-and-published-tables"></a>

**Products and published tables:** see [PD25](#pd25).

<a id="published-tables"></a>

**Published tables:** see [PD25](#pd25).

<a id="ragged-quadratic-scoring-of-m0-m1-and-m2"></a>

**Ragged quadratic scoring of m0 m1 and m2:** see [PS16](#ps16).

<a id="relative-proxy-contrasts-of-released-edges"></a>

**Relative proxy contrasts of released edges:** see [PD26](#pd26).

<a id="release-rule"></a>

**Release rule:** see [PD18](#pd18).

<a id="released-parent-order-release-22"></a>

**Released parent order:** see [PD24](#pd24).

<a id="sibling-as-parent-guard"></a>

**Sibling as parent guard:** see [PD23](#pd23).

<a id="transmitted-state-projection"></a>

**Transmitted state projection:** see [PS06](#ps06).
