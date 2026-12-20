# Read evidence and quality

Evidence converts AD counts into genotype likelihoods, an observation mask and separate founder-exclusion decisions. The read model is calibrated with held-out physical folds; quality rules are empirical models, not known-truth labels. N is sample count and L site count. Inference uses no sample metadata. Read-model and quality approximation/fallback reasons remain explicit in the product.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md), [record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="ec01"></a>
## ec01 VCF/BCF loader policy (record admission, duplicate positions, AD decoding, window decomposition)

Scan each indexed contig for admitted biallelic SNPs, remove all biallelic SNP records sharing a position, then decode AD on that fixed axis. Window ownership is by position, so boundaries cannot split a duplicate run. Decode-count disagreement detects a changing input. Missing or unusable AD is recorded explicitly; input FILTER does not supply site-quality decisions.

Implementation: [contracts/source.py](../../haplotype_reconstruction/contracts/source.py), [science/evidence/parameters.py](../../haplotype_reconstruction/science/evidence/parameters.py), [science/evidence/quality/parameters.py](../../haplotype_reconstruction/science/evidence/quality/parameters.py), [science/evidence/read_model/parameters.py](../../haplotype_reconstruction/science/evidence/read_model/parameters.py), [stages/inputs/vcf.py](../../haplotype_reconstruction/stages/inputs/vcf.py), [stages/inputs/sources.py](../../haplotype_reconstruction/stages/inputs/sources.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N M_in); O(M_in). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec02"></a>
## ec02 Observation-source identity (VCF path, size, mtime_ns, header order; simulation content identity)

**Accretion:** retained with its declared behaviour; see the [accretion register](../developer/accretions.md).

Bind the consumed payload: positions, REF/ALT, AD, AD usability, fallback GT, contig length and loader drops. Compare that content binding before publication or resume; changed consumed content refuses reuse. Path timestamps are provenance, not evidence identity. GT changes where AD is usable do not alter the consumed payload.

Implementation: [contracts/source.py](../../haplotype_reconstruction/contracts/source.py), [stages/inputs/sources.py](../../haplotype_reconstruction/stages/inputs/sources.py), [contracts/samples.py](../../haplotype_reconstruction/contracts/samples.py), [stages/evidence/records.py](../../haplotype_reconstruction/stages/evidence/records.py), [contracts/evidence.py](../../haplotype_reconstruction/contracts/evidence.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N L) consumed-payload hashing/verification per contig, including admitted alleles and observation arrays; timestamps are not the binding.

<a id="ec03"></a>
## ec03 Canonical sample order (name sort at the source) and input-order restoration

Sort the scientific sample axis by name under the explicit run-order convention. Preserve the input axis separately for output restoration. Apply the same permutation to every per-sample array and bind both axis definitions. Names identify individuals but supply no sex, generation or parent eligibility.

Implementation: [contracts/samples.py](../../haplotype_reconstruction/contracts/samples.py), [stages/inputs/sources.py](../../haplotype_reconstruction/stages/inputs/sources.py), [core/ties.py](../../haplotype_reconstruction/core/ties.py), [stages/graph.py](../../haplotype_reconstruction/stages/graph.py), [interface/run.py](../../haplotype_reconstruction/interface/run.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N log N). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec04"></a>
## ec04 Per-site genotype classification EM and clean-site leakage expectation

Compute site genotype likelihood terms, initialise the genotype-frequency mixture, and iterate E/M steps in sample order with the named floors and stopping rule. Return last-E-step moments separately from final-updated frequencies and leakage parameters. A site with no covered samples uses the explicit empty-evidence result.

Implementation: [science/evidence/quality/site_quality.py](../../haplotype_reconstruction/science/evidence/quality/site_quality.py).

Parameters by name: `classification_error`, `classification_heterozygote_alt`, `site_quality`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N M_in x iterations); O(sum of depths); O(N). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec05"></a>
## ec05 Empirical-null clean core (histogram mode, half-maximum widths, local-posterior window)

Choose the empirical histogram range and width, smooth its density, select the declared tied mode, and walk/interpolate its half-maximum boundaries. Derive the clean-core/local-posterior window from that mode. The mode convention is reversible; density normalisation includes observations outside the histogram range.

The core is an estimate from one histogram, so the window is not guaranteed to keep every clean site. The centre is the highest bin of the smoothed histogram. Near the top of a bell-shaped core the density is almost flat, so sampling noise moves that bin by a fraction of the core's standard deviation, and both half-widths are measured from it: an error of d in the centre makes one side's standard deviation too large by d / 1.177 and the other's too small by the same amount. The side whose width is too small ends its window early and the rules that read the window ([ec06](#ec06), [ec07](#ec07)) then remove clean sites from that depth tail. On simulated Poisson total depths without any artefact the first rule removed on average about 0.4 to 0.5 % of 4,000 clean sites (between none and 3.9 % in single draws), 0.07 % of 40,000 sites and 0.02 to 0.05 % of 100,000 to 400,000 sites. The loss is random between contigs, falls on the shallowest or deepest clean sites, and matters on short contigs and small simulated designs; at chromosome-scale site counts it is negligible. With a right-skewed core (gamma shape 20) the window dropped about 1 % of the clean sites, because the half-maximum widths assume a Gaussian shape on each side.

Implementation: [science/evidence/quality/site_quality.py](../../haplotype_reconstruction/science/evidence/quality/site_quality.py).

Parameters by name: `core_posterior_level`, `histogram_smoothing_bins`, `site_quality`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(M log M). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec06"></a>
## ec06 r1 total-depth rule

Fit the clean total-depth window and reject only depths strictly below its lower or above its upper boundary. Equality at either boundary is retained. This rule is calibrated on the contig and is not a fixed global read-depth threshold.

Implementation: [science/evidence/quality/site_quality.py](../../haplotype_reconstruction/science/evidence/quality/site_quality.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N M_in). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec07"></a>
## ec07 r2 per-sample depth-heterogeneity rule

Sum depths over r1-passing sites before dividing to obtain sample means. Fit the clean core of positive log heterogeneity and reject only its upper tail. With no positive reference heterogeneity, retain all sites for this rule and report the reason.

Implementation: [science/evidence/quality/site_quality.py](../../haplotype_reconstruction/science/evidence/quality/site_quality.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N M_in). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec08"></a>
## ec08 r3 homozygote wrong-allele mixture (Poisson clean core vs negative-binomial artefact)

Fit clean Poisson wrong-allele counts against a negative-binomial artefact class on the eligible sites.
Measure the largest change in clean probability after updating both rates, the mixture and the shape. Preserve the fixed chunk reduction, initialisation, constrained Newton/bracketing steps and mixture stopping rules. Apply the recorded clean-versus-artefact comparison; insufficient or boundary information follows the declared fit branch, not an ad hoc error-rate substitute.

Implementation: [science/evidence/quality/site_quality.py](../../haplotype_reconstruction/science/evidence/quality/site_quality.py).

Parameters by name: `clean_posterior_level`, `minimum_artefact_separation`, `site_quality`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(M). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec09"></a>
## ec09 r4 heterozygote-balance two-beta-binomial mixture, labelling, gate and abstention

On sites passing r1–r3, fit the two-component beta-binomial balance mixture from the declared starts in canonical histogram order. Polish candidates, label the clean component, and apply fit/admission/abstention gates before rejection. The best-start ordering is fixed and is not part of convention reversal.

Implementation: [science/evidence/quality/site_quality.py](../../haplotype_reconstruction/science/evidence/quality/site_quality.py).

Parameters by name: `minimum_artefact_separation`, `clean_posterior_level`, `site_quality`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(M). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec10"></a>
## ec10 r5 informativeness (expected carriers), recounted among unflagged samples

Reject sites whose expected non-major-genotype carrier count is strictly below the informativeness threshold. If sample QC flags libraries, rerun the genotype calculation on unflagged samples and replace r5 only. r1–r4 are not recalibrated. The drop-uninformative setting decides whether the recorded r5 bit removes a site.

Implementation: [science/evidence/quality/site_quality.py](../../haplotype_reconstruction/science/evidence/quality/site_quality.py).

Parameters by name: `drop_uninformative_sites`, `minimum_expected_carriers`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: An additional site-mixture fit on unflagged samples when the rule requires it.

<a id="ec11"></a>
## ec11 Site-filter applicability, rule combination, rule bits and record

Fit the allele-oriented quality rules and their sample-QC inputs in the contig's canonical REF/ALT coding.
Report fitted ALT quantities in the input coding.

If filtering is disabled or calibration is inapplicable, retain all sites and record why. Otherwise execute r1, r2, r3, r4, initial r5, sample QC, then the r5 recount. OR only applied rules to form the kept mask; preserve every rule bit and distinguish singly removed sites.

Implementation: [science/evidence/run.py](../../haplotype_reconstruction/science/evidence/run.py), [stages/evidence/tasks.py](../../haplotype_reconstruction/stages/evidence/tasks.py).

Parameters by name: `enabled`, `minimum_calibration_sites`, `site_quality`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N M_in); O(M). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec12"></a>
## ec12 Sample QC: carriers, eligible cells, composite fragment weights and regions

Construct carrier thresholds from the clean error law, identify eligible/minor cells and assign them to regions.
Use the contig's canonical REF/ALT coding for tied read totals and for the orientation of the fit bins. Report
ALT balance in the input coding.
Weight each cell by 1 / (1 + Σ phi(distance)) over the other eligible cells of the same sample. The working curve
uses the bins inside the fitted read-sharing range and any supported weights from the first omitted octave. An
unresolved fit uses every measured bin. Neighbours across processing tiles are included. The curve is constant on
each bin, so a cell's sum is the bin weights times the counts of its sample's cells in each bin. These counts come from
moving endpoints in each sample's sorted cells: the cost per cell grows with the number of weighted bins, not with the
cells inside the reach. Complete cells are weighed once they outnumber the cells they are weighed against, so a long
or unresolved range does not repeat the sort for every tile (4.22; a pair loop made long ranges quadratic).

Implementation: [science/evidence/quality/sample_quality.py](../../haplotype_reconstruction/science/evidence/quality/sample_quality.py).

Parameters by name: `carrier_tail_level`, `artefact_regions`, `sample_quality`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N M_pass). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec13"></a>
## ec13 Sample QC: per-library null/alternative mixture fits with regional artefact shares

Fit a per-library null mixture, then warm-start alternatives in ascending foreign-fraction order; fit every fraction
after the first also from the null's weights (with the starting share) and keep the better fit, which continues the
warm-start chain (the pivoted M-step cannot leave the all-foreign vertex, so the chain alone can stop below a
fraction's maximum).
Use the larger of half `minimum_foreign_fraction` and twice the clean error rate as the detection floor.
Bound the grid by half the lowest clean heterozygote mean across both allele orientations, multiplied by
`heterozygote_floor_ratio`. Retain the strictly best alternative’s weights and polish the null from them. Regional artefact shares remain part of the mixture. The warm-start path and pivot rule are model decisions, not interchangeable optimiser conveniences.

Implementation: [science/evidence/quality/sample_quality.py](../../haplotype_reconstruction/science/evidence/quality/sample_quality.py).

Parameters by name: `minimum_foreign_fraction`, `heterozygote_floor_ratio`, `heterozygote_depth_classes`, `sample_quality`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(G I (B Q^2 + (J Q)^3 + R_B S_b)). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec14"></a>
## ec14 Sample QC: statistic, working threshold, applicability guards and flags

Check minimum sample/cell and fraction-separation applicability first. Profile finite alternatives against the null, take the fixed first maximum, and form the nonnegative likelihood-ratio statistic. Flag a library inclusively at the working threshold. Record inapplicability; flagged libraries affect r5 and founder construction, not their own later phasing. Leave the reported foreign amplitude empty when its fitted mixture share is zero.

For each library with an eligible cell, the report gives two working 80% power limits. At amplitude
$a$ and foreign share $c$, let $q_b(k)$ be the fitted ordinary null law for the cell's orientation and
depth class, $r$ its region, and $A_b(k)=1/(d_b+1)$. The null law is
$p_{0b}=(1-\pi_r)q_b+\pi_r A_b$. Hold the fitted $\pi_r$ fixed and use
$p_{1b}=(1-\pi_r)[(1-c)q_b+c\,\mathrm{Bin}(d_b,a)]+\pi_r A_b$.
Sum $2w_b D_{\mathrm{KL}}(p_{1b}\,\|\,p_{0b})$ over the eligible cells, using the composite weights and
all possible minor-read counts. The target is the noncentrality whose one-degree-of-freedom
chi-square survival at the run's threshold equals 0.8. Find the first target crossing within
$[a_{\min},a_{\mathrm{hi}}]$ by bisection with interval bounds, since the expected statistic can fall
over part of that range. If the target is unattained, report the cap with its flag.

For an unsequenced same-population donor, $c=c_{\mathrm{pop}}$, the contig median of each library's
sole-carrier count divided by its eligible-cell count, omitting libraries with zero eligible cells.
Report twice the amplitude to express the foreign read fraction under heterozygosity. For a donor
with fixed differences in all eligible cells, use $c=1$ and report the amplitude directly. The limits
are library-specific and uncalibrated. The working power law uses fixed nuisance fits and composite weights.

Implementation: [science/evidence/quality/sample_quality.py](../../haplotype_reconstruction/science/evidence/quality/sample_quality.py).

Parameters by name: `minimum_samples`, `carrier_tail_level`, `enabled`, `sample_quality`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N) for the flag decisions. The detection-limit kernel scans the regional histogram once.
It builds the null over each observed orientation and depth, then visits the full count support in the
nonempty region groups for each bisection interval. Libraries are processed in parallel.

<a id="ec15"></a>
## ec15 Sample QC: inherited-segment report

Identify paired near-private carriers, classify heterozygote-like cells, then sort by sample, partner and position.
Group cells into events using the fitted read-sharing range and split inherited regions at their configured gaps.
Report regions meeting the event threshold for unflagged samples. Cell counts and read fractions include the complete
pair region. This is a diagnostic, not a parent call.

Implementation: [science/evidence/quality/sample_quality.py](../../haplotype_reconstruction/science/evidence/quality/sample_quality.py).

Parameters by name: `segment_gap_bp`, `segment_minimum_events`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(near-private cells log). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec16"></a>
## ec16 Read-model emission family (binomial homozygotes, beta-binomial heterozygote, prefix sums)

Evaluate binomial homozygote and beta-binomial heterozygote emissions using common prefix terms. Reduce sample contributions in the declared order without reassociation. The concentration parameter models heterozygote overdispersion; genotype mixtures and model selection are separate operations.

Implementation: [science/evidence/read_model/emission.py](../../haplotype_reconstruction/science/evidence/read_model/emission.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(C + D); O(N C). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec17"></a>
## ec17 Calibration histograms and physical folds

Admit calibration cells within the declared depth range, count depth/ALT histograms per sample, and assign physical-position folds. The split is relative to the contig's physical span `[p_lo, p_hi]` of kept sites (length `span`), not to absolute positions. The span holds `m = max(1, (span + 2 * fold_window_bp) // (4 * fold_window_bp))` mirrored cycles. Each half of the span, measured from its own end towards the midpoint, is cut into `2 m` quarters of `span / (4 m)` bp, and the quarters follow the pattern held-out, training, training, held-out (`H | T | T | H`) from the end inwards. The first quarter at each end is therefore held out, and inside the contig held-out and training blocks of two quarters alternate. The quarter width equals `fold_window_bp` only when the span is a whole multiple of four windows; with two cycles it lies between 0.75 and 1.25 windows. A span below six windows (6 Mb at the 1 Mb default) has one cycle: the outer quarters `4 * (pos - p_lo) < span` (stretch 0) and `4 * (p_hi - pos) < span` (stretch 1) are held out and the central half trains. Nine sites at 0, 0.5, ..., 4 Mb train on the central five, 1 to 3 Mb. If several cycles leave the training or the held-out side empty, the split falls back to one cycle; if an interior physical gap still leaves a side empty over a positive span with at least three sites, the same quarter rule applies to site-order rank. A contig whose sites share one position, or that none of these rules can split, trains on every site and holds none out. Every split is exact under chromosome mirroring and 0/1 REF/ALT exchange. Preserve complete-cell counts and fixed fold geometry. Training and held-out evidence stay separate; computational tiles do not define statistical folds. Fit and score the nested read-model candidates in the contig's canonical REF/ALT coding, then express fitted ALT-oriented parameters (heterozygote balance logits, genotype-mixture logits and pooled balance mean) in the input coding.

Implementation: [science/evidence/read_model/calibrate.py](../../haplotype_reconstruction/science/evidence/read_model/calibrate.py).

Parameters by name: `maximum_fit_depth`, `fold_window_bp`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec18"></a>
## ec18 Shared-binomial fit: EM starts, stationary polish, endpoint equivalence and representative

Sort training histograms by content, polish the EM starts and keep one
representative of each numerically distinct mode. Average symmetric logits
with weights proportional to the likelihoods of these representatives.
Score the resulting model on the training histogram. Near an absent class
or a separation boundary, interpolate toward a nested fit using the
likelihood gain, with the transition spanning 6 to 14 nats. Record the
training score at the actual returned parameters.

Pure-heterozygote and pure-homozygote alternatives assign zero probability to the absent genotype class
in both training and held-out prediction. The error channel remains active. Finite boundary logits
initialise the sample fits only. The 10-nat selection budget is a decision rule without a chi-square calibration.

Implementation: [science/evidence/read_model/fit.py](../../haplotype_reconstruction/science/evidence/read_model/fit.py).

Parameters by name: `em_starts`, `em_maximum_iterations`, `em_tolerance_per_observation`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N C). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec19"></a>
## ec19 Pooled sample binomial (diagonal-Laplace empirical Bayes)

Try a symmetric interior start when a sample's unregularised mixture
contains a component below 0.001. Require an improved likelihood and
separated classes. Curvature alone cannot trigger or suppress this check.

Fit sample-local binomial coordinates, estimate diagonal curvature/variance, and fit pooled hyperparameters from finite informative samples. Use the shared value when variance information is insufficient and a point mass when the between-sample variance is at its boundary. Refit with the empirical-Bayes prior; weak curvature is not treated as precise evidence.

Implementation: [science/evidence/read_model/fit.py](../../haplotype_reconstruction/science/evidence/read_model/fit.py).

Parameters by name: `polish`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(C). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec20"></a>
## ec20 Joint sample beta-binomial (shared heterozygote concentration)

The pooled binomial fit supplies starting values and the between-sample variances for logit error and logit
balance. The joint fit holds these variances fixed and re-estimates the two cohort means together with the
sample effects, nuisance genotype mixtures and shared heterozygote concentration. For an effect with zero
variance all samples share one fitted logit. With positive variance the training log likelihood includes the
penalty $-\sum_i (x_i-\mu)^2/(2\tau^2)$, where $x_i$ is the effect for sample $i$, $\mu$ is its fitted mean
and $\tau^2$ is its pooled variance. A common level estimated under a binomial model can absorb
heterozygote overdispersion as excess read error. Re-estimation allows that error rate to fall when the
beta-binomial family can explain those observations. The bounded L-BFGS-B fit reports its own convergence,
with no separate Newton step. Held-out prediction determines model selection.

Implementation: [science/evidence/read_model/fit.py](../../haplotype_reconstruction/science/evidence/read_model/fit.py).

Parameters by name: `initial_heterozygote_concentration`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N C). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec21"></a>
## ec21 Held-out stretch scores and sequential nested model selection

Sum held-out log-predictive gains by physical stretch (the held-out blocks of [ec17](#ec17): the outer quarter at each end and each interior pair of held-out quarters, `m + 1` stretches for `m` cycles) in sample order, discard unexposed stretches, then compare nested candidates sequentially: a more complex candidate replaces the current one when its total held-out gain is positive. This is a model choice, not a release, so the [error budget of a released call](release.md) does not apply: the held-out gain is an unbiased estimate of the predictive difference, and between nearly equal models either choice is harmless (on six simulated designs a two-standard-error margin changed no final choice). The gain's standard error over the stretches is reported. Non-finite complex candidates are skipped; an unusable baseline invokes the fixed fallback.

Implementation: [science/evidence/run.py](../../haplotype_reconstruction/science/evidence/run.py), [science/evidence/read_model/calibrate.py](../../haplotype_reconstruction/science/evidence/read_model/calibrate.py).

Parameters by name: none.

Cost and scope: O(N L); O(M C N). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec22"></a>
## ec22 Fixed binomial fallback and fallback reasons

Use the fixed binomial model when calibration is disabled, folds lack admitted evidence, the shared fit is unresolved/failed, or its predictive total is non-finite. A failed complex fit alone does not discard a valid simpler candidate. A joint-fit exception keeps the fitted sample-binomial candidate in held-out selection; a pooled-fit exception leaves only the shared binomial candidate. Record either exception as complex_fit_failure. Return a typed fallback reason for the application layer to report.

Implementation: [science/evidence/read_model/calibrate.py](../../haplotype_reconstruction/science/evidence/read_model/calibrate.py), [science/evidence/read_model/fit.py](../../haplotype_reconstruction/science/evidence/read_model/fit.py), [stages/evidence/tasks.py](../../haplotype_reconstruction/stages/evidence/tasks.py), [science/evidence/run.py](../../haplotype_reconstruction/science/evidence/run.py).

Parameters by name: `fixed_error`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: Constant rule construction plus the represented diagnostic fields.

<a id="ec23"></a>
## ec23 Genotype-likelihood application, validation and the observation mask

Build per-sample prefix tables and a bounded-depth lookup; evaluate deeper cells with the same expression. Require zero-depth likelihoods to be exactly neutral and observed likelihoods finite, nonnegative and normalised. The lookup depth changes cost, not the emission model or observation mask.

GL storage is chosen automatically for each sample and contig. Under the fixed/shared binomial, sample-binomial and sample-joint models, the fitted error and heterozygote parameters are fixed within a sample/contig. A site's normalised triple therefore depends only on its integer REF/ALT depth pair. There are no site-specific emission parameters or genotype priors; `(0, 0)` has the literal float64 `1/3` triple. The stage evaluates the triple once for each distinct depth pair of a sample, with the same prefix-table arithmetic as the dense path, and validates it there (finite, nonnegative, normalised). It does not build the dense array first and compares no coded triple with a dense one.

For `D` distinct depth pairs and `L` sites, choose the smallest unsigned index type whose zero-based codes represent `D - 1`: uint8 through 256 pairs, uint16 through 65,536, then uint32 through 4,294,967,296. The automatic byte-cost rule strictly requires `32*D + width*L + 17 < 33*L`. A dense cell contains three float64 GLs (24 bytes), two int32 counts (8 bytes) and a bool mask (1 byte). A table entry is the exact float64 triple and int32 pair (32 bytes); maps add 17 bytes per sample and one final eight-byte offset per contig. Actual aggregate container bytes must also beat the joint dense total. There is no user setting, depth cap, saving-margin requirement or construction-admission threshold.

Each coded pair recovers its counts exactly; `(0,0)` is unobserved. The same code stream and pair table therefore serve GL, counts and flags. Dense fallback rows alone retain separate count and mask arrays. `PairArray` borrows the likelihood source and only its own fallback field. A founder mask adds excluded-row flags without copying a contig mask or changing raw counts/GLs.

The count-based encoder handles common pairs with a direct grid. For deeper counts it groups packed
integer keys and records the inverse labels in site order. A stable byte-wise radix order handles
large tails. Workers only retain small plans across samples. Site/sample QC, model calibration and discovery-depth
classification still consume their dense input counts before final encoding.

Explicit gathers materialise identical ordered GL, count and mask slices. Discovery block/window declarations are lazy for both GL and mask. Relatedness frequency and pedigree availability use bounded site gathers; painting uses checkpoint windows. Assembly, pedigree exclusion, refit, phase and painting-report APIs keep consumer-local dense projections where the consumer boundary requires them. No full coded count/mask rows are stored alongside their codebook.


Implementation: [science/evidence/likelihoods.py](../../haplotype_reconstruction/science/evidence/likelihoods.py), [science/evidence/run.py](../../haplotype_reconstruction/science/evidence/run.py), [science/evidence/read_model/emission.py](../../haplotype_reconstruction/science/evidence/read_model/emission.py), [stages/evidence/tasks.py](../../haplotype_reconstruction/stages/evidence/tasks.py).

Parameters by name: `lookup_depth`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Likelihood cell evaluation and coding take O(N L) work plus per-sample depth-prefix and lookup work.
Planning scratch is O(L) per active worker. Final joint storage must be strictly smaller than
33 N L bytes. GL/mask projections use an 8 MiB workspace target, at most 2048 sites per tile, with at
least one site even when the sample axis alone exceeds that target.

<a id="ec24"></a>
## ec24 Discovery sites and per-site empirical genotype information

Use exact integer depth sums and the inclusive discovery-site threshold (`minimum_total_depth`) to mark `discovery_sites`. Compute map-free per-site empirical genotype mutual information `site_information: float64[L]` (in nats per active founder-view sample) strictly from normalised founder-view genotype likelihoods and cohort genotype frequencies `(q0, q1, q2)`, without sample metadata. At each discovery site with at least two observed active samples, form sample genotype posteriors $p_{s,g} \propto q_g L_{s,g}$ using the 0/1-symmetric normaliser $(a_0 + a_2) + a_1$ and symmetric Shannon entropy $H(p) = -(p_0 \ln p_0 + p_2 \ln p_2) - p_1 \ln p_1$, and evaluate

$$\mathrm{MI}_j = \frac{n_{\mathrm{obs}}}{n_{\mathrm{act}}}\left(H(\bar{p}_j) - \frac{1}{n_{\mathrm{obs}}}\sum_{s \in \mathrm{obs}} H(p_{s,j})\right),$$

snapped to `0.0` below `1e-12` (`_INFO_ZERO_SNAP`). Non-discovery sites, monomorphs, fixed-heterozygote paralogs, uniform-GL cells, and sites with fewer than two observed active samples receive exact `0.0`; the computation is bitwise invariant under 0/1 REF/ALT exchange. Evidence stores `site_information` and keeps the evidence product map-free; discovery blocks are partitioned dynamically downstream in the observation pilot and discovery stages from `(positions, genetic_map, site_information, discovery_sites)` ([di01](discovery.md#di01)).

Implementation: [science/shared/information.py](../../haplotype_reconstruction/science/shared/information.py), [science/evidence/run.py](../../haplotype_reconstruction/science/evidence/run.py), [stages/evidence/tasks.py](../../haplotype_reconstruction/stages/evidence/tasks.py), [science/evidence/parameters.py](../../haplotype_reconstruction/science/evidence/parameters.py).

Parameters by name: `minimum_total_depth`, `discovery_sites`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<a id="ec25"></a>
## ec25 Founder view and sample quality

The binary contamination flag is a reporting decision. Let $w$ denote the library's clean fraction,
the complement of the cubic smoothstep across six likelihood-ratio statistic units on either side of
the reporting threshold. This is a working evidence weight. It has no external probability calibration.

The r5 recount and the empirical site-information calculation weight library contributions by $w$.
The cohort and leave-one-out fits, observation pilot, discovery, selection, assembly and founder refit
read normalized founder likelihoods $wL_g+(1-w)/3$. Zero weight masks the observation altogether.
The checkpoint stores $w$ and the unmodified likelihoods so that painting and the sample's own
phase use its original evidence. Carrier contributions in phase and their leave-one-out subtractions
use the same weight. Count-based yield estimation and site-error calibration also account for the
fraction replaced by the independent downstream contamination correction.

Implementation: [stages/evidence/records.py](../../haplotype_reconstruction/stages/evidence/records.py), [contracts/evidence.py](../../haplotype_reconstruction/contracts/evidence.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(N L) observation-mask storage per founder view when exclusions require a private mask; evidence arrays remain shared.

<a id="ec26"></a>
## ec26 Evidence record, report, identity, resume and published QC tables

Derive the evidence identity from the consumed source and scientific parameters, then reuse a compatible checked product or compute and publish a new typed product. Store observations, quality/read-model decisions and diagnostics with explicit roles. Report tasks render QC separately; timers do not enter identity.

New evidence publications use schema 5, storing `site_information: float64[L]` alongside cohort and leave-one-out genotype frequencies and omitting fixed block spans (discovery blocks are built downstream from the genetic map and `site_information`). Non-observation fields and decisions/diagnostics are unchanged. A dense contig stores `gl_encoding="dense"` and its original arrays. The accepted GL-only `gl_encoding="coded"` layout remains readable. New joint publications use `gl_encoding="paired"`, flat numeric `gl_*` fields, `counts_dense[Ndense,L,2]` and `observed_dense[Ndense,L]`; whole-contig `counts` and `observed` fields are omitted. Existing numeric checkpoint and worker transport formats carry these arrays without expansion or another copy of the shared code stream.

The adapter reads schema 5 (dense, coded or paired GL encoding) under an explicitly expected derivation. `load` preserves resident GL and mask sources and includes a count source only when requested. The mask never retains dense fallback counts. `open_arrays` exposes the three logical names over shared physical code/pair handles and only the dictionary rows requested by each window. `load_arrays` and `load_dense` stream explicit dense projections directly into one final destination, including caller-owned destinations. For a sample window of W sites, dictionary lookup sorts/deduplicates W codes (O(W log W) work, O(W) scratch), decodes at most min(D, W) rows in consecutive runs, and restores the requested order. Interleaved sample batches do not reread whole D-row dictionaries. Over a complete pass, requested dictionary bytes are O(N L), with O(N L log W) lookup work; physical compressed-chunk reads additionally depend on the store's bounded shared cache and code locality. Identity validation remains separate from the format check; public readers rebuild current derivations.


Implementation: [stages/evidence/records.py](../../haplotype_reconstruction/stages/evidence/records.py), [contracts/evidence.py](../../haplotype_reconstruction/contracts/evidence.py), [stages/evidence/tasks.py](../../haplotype_reconstruction/stages/evidence/tasks.py), [science/evidence/run.py](../../haplotype_reconstruction/science/evidence/run.py), [outputs/reports/evidence.py](../../haplotype_reconstruction/outputs/reports/evidence.py).

Parameters: supplied typed inputs and the stage’s [parameter record](../reference/parameters.md); any convention is an explicit [tie policy](../developer/ties.md). This unit has no additional independent setting.

Cost and scope: O(M_in). These terms describe the unit’s work/storage dimensions; iteration and candidate limits are the named parameters above.

<!-- named mechanism anchors -->

## Named mechanisms

<a id="records"></a>

**Records:** see [EC26](#ec26).

<a id="sample-order"></a>

**Sample order:** see [EC01](#ec01).

<a id="sample-quality"></a>

**Sample quality:** see [EC12](#ec12).

<a id="stage"></a>
<a id="stage.4"></a>

**Stage:** see [EC26](#ec26).

<a id="ec28"></a>
## ec28 Read-sharing curve (depth covariance between nearby sites)

Estimate read sharing from read depths on the contig's r1–r4 evidence axis, or on all SNPs when site filtering
does not apply. Two sites closer than the sequenced molecules can share molecules, so their depths covary within a
sample. The fitted molecular phi(d) models the share of reads at one site that also give a base d bp away.

**Estimator.** With n[i, s] the depth of sample i at site s, w_i the sample's share of the contig's reads, a_i = N w_i
its depth factor and b_s the site's mean depth, the residuals e[i, s] = n[i, s] - w_i n[., s] use one factor per
sample and contig. Every pair of sites of every lag bin is counted (bins: fixed edges to 1 kb, then half-octaves to a
quarter of the contig's span). A sample's covariance is modelled as a part linear in its depth factor, Poisson
sampling of shared reads, and a part quadratic in it, a sample-specific pattern of read intensity along the contig
(regional depth, missing tracts, copy number): Cov_i(n_s, n_t) = a_i sqrt(b_s b_t) phi(d) + a_i^2 Q[s, t]. Two
weighted least-squares fits per bin over the samples follow: the pooled fit reads every covariance as shared reads;
the split fit estimates both parts, its linear part being the sharing. Both are corrected for the fitted factors by
the exact centring map M of the binned linear part. The published curve takes from the pooled value a share
g_k = s_k^2 / (s_k^2 + v_k) of the pooled-minus-split difference, limited to the interval [-s_k, s_k]; v_k is the
jackknife variance of the difference and s_k = r_k D the largest intensity part the pooled value of bin k can hold. D
is the lag-0 statistic over the least value its linear part can take; r_k is the depth weight of the bin's pairs over
that of lag 0. The combination is made before the centring inverse, and one curve, M^-1 of the result, is published
for every measured lag. The bound s_k holds in expectation under three assumptions: reads are sampled at least as
dispersed as Poisson; the sharing at each lag lies between zero and the positive part of the pooled curve; the
intensity pattern has the same relative variance at every site. D is a fitted value, not a confidence bound.

**Identification.** The split needs samples of different depth. A bin whose two regressors are collinear in the full
fit or in any delete-one fit, or a contig with fewer than three samples with reads, is undetermined: the pooled value
is published with g = 0, and `split_determined` and `unseparated` say so. With depths equal up to sampling the split's
variance is large and the pooled value is published likewise. The pooled value is an upper estimate of sharing only
where the intensity covariance at that lag is non-negative.

**Range and status.** Sample QC weighs a cell by 1 / (1 + sum of working phi over its neighbours). With nu_k the mean number
of neighbours a site has in bin k, S the sum of nu_k times the signed estimate over the bins below R and T the same
sum over the octave [R, 2R), the range r_phi is the smallest edge R at which counting the octave is not expected to
lower the error of the sum: not (T > 0 and T^2 > 2 Var T + 2 Cov(S, T)), variances by delete-one-sample jackknife.
The rule is greedy and local: it gives a sufficient reason to extend, not the range of least total error, and it is
not a test of absence. Status: `none_detected` (range 0), `resolved_within` (the rule stops inside the measured lags:
a decision about the range, not a certificate of accuracy) or `unresolved` (sharing still countable at the largest
measured lag, fewer than three samples with reads, or sites that do not determine the curve). The fitted weights
are max(estimate, 0) in retained bins and zero elsewhere. An unresolved fit retains every measured bin. Final
evidence adds supported first-omitted-octave weights to the sample-QC working curve as described below. Relatedness
enforces the fitted range for B3 spacing when resolved; when unresolved, the range arrives as 0 so read-sharing spacing
is a no-op and relatedness's Morgan and map-free symmetric thinning budget ([rl03](relatedness.md#rl03)) acts alone.
It also reports the working reach, which can extend beyond the fitted range.

**Record.** One per contig beside the evidence record, read by field name; another layout is refused.

| Field | Scale | Meaning |
|---|---|---|
| `edges`, `pairs`, `samples`, `sites`, `horizon_bp` | bp, counts | lag bin edges, pairs per bin, the largest measured lag |
| `excess`, `standard_error` | centred | the signed fitted curve and its jackknife error (conditional on the fitted factors and g) |
| `retained`, `phi_bins`, `range_bp`, `status` | mask, phi, bp, label | the fitted-range bin mask, fitted working weights, fitted range and its status |
| `applied_tail` | phi | added working weights aligned to the lag bins, or null when no bin is added |
| `pooled`, `pooled_se`, `split`, `split_se` | centred | the two fits (split: the pooled value and an infinite error where undetermined) |
| `split_share`, `split_determined` | 1 | g per bin; whether the full fit and every delete-one fit determine the split |
| `dispersion`, `poisson_dispersion`, `poisson_dispersion_se` | centred | lag 0 of the pooled fit and of the split's linear part (1 for Poisson sampling) |
| `excess_dispersion`, `pair_depth_ratio`, `intensity_scale` | uncentred | D, r_k and s_k = r_k D |
| `unseparated`, `clipped` | uncentred | (1 - g_k) s_k, the intensity part the curve may still hold; the part of the correction beyond s_k, held back |
| `depth_spread`, `correction` | 1 | coefficient of variation of the samples' depth factors; 1 - sum of squared depth shares |
| `omitted`, `omitted_upper` | neighbours x phi | the fitted omitted-octave weight and its one-sided 95 % upper limit, both before applying the tail |
| `neighbour_weight` | neighbours x phi | mean over evidence sites of the sum of composed working phi over other sites |
| `neighbour_weight_se` | neighbours x phi | delete-one-sample jackknife standard error of the signed neighbour mass at the fixed fitted range |

Uncentred fields are pair sums over the pair weights before the centring inverse; they are conditional on the three
assumptions above. `clipped` beyond the split's error is evidence to examine (an assumption may fail on that contig,
or the split may be in error), not proof of a cause.

**Measured limits of the fitted curve.** These checks used known-truth simulations of 60 samples (94 cases, 697
contigs) and descriptive TroMau evidence. Simulation ratios divide the fitted-range weight by the true weight.

- Clean reads: paired-end 0.99-1.01 per contig; 3 kb reads 0.99-1.05; 30 kb reads 0.91-1.09.
- Sample-specific regional depth with samples of different depth: paired-end case medians 0.97-1.07, contigs
  0.85-1.16; long reads medians 0.91-1.22, contigs 0.43-1.72.
- Long reads with contig-scale missing tracts: case medians 1.23-1.72, contigs 0.19-2.97. The range stops at 16-128 kb
  on most contigs although sharing reaches 250 kb, and some contigs run on. Three pre-registered tolerances failed
  there; this is the precision of this split and range rule on those designs, accepted as a limit.
- Paired-end reads with missing tracts and a depth spread of 0.6: case medians 0.92-1.53, contigs 0.00-2.35; 9 of 128
  contigs have a range beyond 10 kb. At 0-25 bp the estimate is 0.026 high on average: for a positive intensity part
  the limit at s_k stops corrections that are too large and lets through ones that are too small.
- TroMau: the limit holds back 0.016 at 0-25 bp on 21 of 22 contigs. Within the model this is a depth-associated
  component of the short-lag covariance; it does not identify regional depth or mixed libraries.
- Equal depths with regional depth: not separable from depths; the pooled value is published and flagged, at 0.48-0.57
  of the true weight on the simulated cases.
- Labels: about one contig in ten without sharing is labelled `resolved_within` at 25-100 bp with phi below 0.001;
  its weights are within 0.1 % of 1. A contig of 2,048 sites and 24 samples is labelled resolved at a ratio of 1.50.
- One contig-wide curve is fitted. Differences in sharing associated with library depth can be confounded with
  intensity. Sharing in later octaves can fall outside the fitted range.

Implementation: [science/evidence/read_sharing.py](../../haplotype_reconstruction/science/evidence/read_sharing.py),
[science/evidence/quality/site_quality.py](../../haplotype_reconstruction/science/evidence/quality/site_quality.py),
[stages/evidence/records.py](../../haplotype_reconstruction/stages/evidence/records.py).

Parameters by name: none is fitted to data. Fixed choices of resolution and numerics: `FINE_EDGES_BP`, `UPPER_Z` and
the rank tolerances documented in the module.

With D lag bins (about 40), pair sums and geometry take O(N L D + L D²) time.
D grows logarithmically in physical span. Every lag is retained. Independent stripes of consecutive
sites bound the number of boundary searches and intermediate tables at 256, irrespective of L and
thread count. Scratch excluding the input depths is O(L + N D + D²) with bounded sample batches.
The final inversion costs O(D³) and the jackknife projections O(N D²) on the short lag axis.


### Read-sharing working weights in the first omitted octave

The final evidence fit uses the site axis surviving r1–r4, or all sites if the site filter was off or did not
apply. For a positive interior fitted range, consider the same occupied bins in its first omitted octave as
the range rule, with the next occupied bin used when that octave is empty. Take anchors every
max(1, floor(number of sites / 4096)) sites and count both directions of each positive-distance anchor–partner
pair. In each bin estimate 1 − Σ(Dᵢ − Dⱼ)² / Σ(Dᵢ + Dⱼ) using the total allele depths and all sample rows.
The nominal one-sided lower limit subtracts the sum of the delete-one-sample and delete-one-1 Mb-block
jackknife standard errors times the normal quantile at 1 − .05 / (number of occupied bins tested). A block
deletion removes pairs touching either endpoint in that block. Require at least two positive-exposure samples
and blocks and finite estimates on both deletion axes. The positive part of that limit enters the working
curve. A conservative bound on the integer depth moments ensures exact float64 accumulation.

This is a conservative working contribution under the conditional Poisson depth model. Shared molecules contribute
positively to the ratio of expected moments and intensity differences subtract a squared contrast. The limit is
conditional on the fitted range and uses two marginal jackknives. It provides no calibrated global coverage across
contigs. The contig record stores the added bins as `applied_tail`. The working reach includes the last positive bin,
and the mean neighbour mass includes the addition. The fitted range still sets B3 marker spacing and sample-QC
segments. The omitted-mass diagnostic, signed jackknife, neighbour-weight standard error, and read-library split and
survival inputs describe the original fit. The per-library fits do not calculate the added weights.

Implementation: [science/evidence/read_sharing_tail.py](../../haplotype_reconstruction/science/evidence/read_sharing_tail.py).
Two depth prefixes per active sample lane accumulate the directed and block-deletion moments without enumerating
pairs. Work scales with sites plus tested bins times the sum of anchors and occupied blocks, per sample.

### Read sharing (diagnostic)

The calibration report includes a one-sided scan for the all-sample library and for each distinct accepted split
membership. The scan holds those sample IDs fixed across all analysed contigs. The record identifies the contigs
and local library numbers where each split membership was published. Split discovery uses the same data.

Evidence stores the centred delete-one estimates as float32 on the canonical sample axis, with one column per
usable lag bin. Its masks identify those bins and the samples with reads. The signed excess, pair counts and bin
edges are already part of the contig record. The report projects these measurements onto the survival fit's
length grid from the run manifest (`parameters.painting.read_state`).

For each configured length, the weight of a measurable lag bin is its number of site pairs times the bin
average of the triangular overlap divided by the template length. The signed excess curve gives the numerator.
Centred delete-one estimates, times minus the square root of (n − 1)/n for the n samples with reads on that contig,
give the sample contributions. A sample with no reads contributes zero on its canonical row. Numerators and sample
rows are summed across contigs before dividing each score by the Euclidean norm of its pooled rows. The table gives
the maximum T, winning grid length in bp, approximate conditional p-value and T with each contributing contig omitted.
An unavailable statistic is null. Each of 9,999 multiplier draws flips one sign per sample across the entire library.
The tail count includes the observed draw in numerator and denominator. Simulation runs use the realised seed, and
VCF runs use the fixed reference seed 421. Each split stream also binds the sample IDs.

The approximate conditional p-value is invalid against regional depth-intensity variation (independent-read
simulations with regional depth variation gave p = .0047 and .0066). The calibration's family-wise rule continues
to select the read state.
