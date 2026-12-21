# Shared observation model and pilot

Let $L(g)$ be the raw genotype likelihood at dosage $g$, including read-level base errors, and let $q$ be the site's
cohort genotype law excluding the scored sample. In the retained branch, each homologue independently flips its
apparent allele once per sample and site with probability $d$. All calls from that homologue at the site use the
same apparent allele and have independent base errors conditional on it. At probability $\epsilon$ the genotype
is a cohort draw and the reads follow its raw likelihood. A stage with genotype probabilities
$p(g)$ scores $\sum_g p(g)L'(g)$, where

$$L'(g)=(1-\epsilon)(K_dL)(g)+\epsilon B, \qquad B=\sum_gq(g)L(g).$$

For unordered dosages the three rows of $K_d$ are
$((1-d)^2,2d(1-d),d^2)$, $(d(1-d),(1-d)^2+d^2,d(1-d))$, and $(d^2,2d(1-d),(1-d)^2)$.
For ordered configurations $K_d=F\otimes F$, with $F_{aa}=1-d$ and $F_{a,1-a}=d$. Each ordered read-class factor
uses $[(1-\epsilon)K_d(L\kappa_c)+\epsilon B]/L'$. The same raw $B$ centers the assembly score as $\log(L'/B)$
and supplies the redraw for read-state and dosage-likelihood scores. For $d>0$, $q\cdot L'$ generally differs from $B$.
Mixed likelihoods retain their raw scale, and a flat likelihood stays flat.

Before calibration, $d=0$ and the evidence law comes from fitting the site genotype frequencies without the
scored sample. EM starts from the full-cohort fit. If it reaches 500 steps, a damped Newton solve on the
two-dimensional simplex finishes the same Dirichlet half-count MAP. The painting
calibration estimates $d$ and the outlier rates jointly from held-out predictions. Painting uses the cohort mean of
the other samples' reference predictions. Later stages use their painting predictions where available and the evidence
law elsewhere.

The shared apparent allele models a genotype-level call error, such as a site where several reads from one homologue
support the wrong allele. At base error $e$, two ALT calls from one physical REF homologue have retained likelihood
$(1-d)e^2+d(1-e)^2$. Independent flips on each molecule would give $[e+(1-2e)d]^2$, equivalent to raising the
per-read base error. The item 8 parameter-recovery simulator draws one flip per sample, site and homologue before
drawing its own reads. A carried named donor is scored by the recipient's own factor. A single independent donor
call has its own apparent allele under $F$, so its ALT-call probability for physical ALT probability $a_D$ is
$e+(1-2e)[(1-d)a_D+d(1-a_D)]$.

<a id="ob02"></a>
## ob02 The allele-loss (miss) channel

A site $j$ can lose the evidence of one allele at its variant cells: a caller misses the ALT allele at most carriers of
a "hard" site, and the cell's retained reads look homozygous REF whatever its genotype (the simulator's reference
blocks keep the block's depth and report zero ALT reads; in a joint call set ALT alignments are lost at a
heterozygote). This is an observation event, not a departure of the genotype from the model, and it is modelled
conditional on the retained depth, at the site's rate $m_j$, on the raw likelihoods before the misread and the redraw.
The pipeline is equivariant under swapping the allele labels REF and ALT, so the loss runs in either direction with
one law: ALT loss,

$$L_m(0)=L(0),\qquad L_m(1)=(1-m_j)L(1)+m_jL(0),\qquad L_m(2)=(1-m_jf)L(2)+m_jfL(0),$$

or REF loss, the same law with the labels exchanged,

$$L_m(2)=L(2),\qquad L_m(1)=(1-m_j)L(1)+m_jL(2),\qquad L_m(0)=(1-m_jf)L(0)+m_jfL(2).$$

A site's rate carries its direction as a sign (positive: ALT loss; negative: REF loss at the rate's magnitude). Then
$L'(g)=(1-\epsilon)(K_dL_m)(g)+\epsilon B_m$ with $B_m=\sum_gq(g)L_m(g)$, $q$ the latent cohort law (the painting's
predicted dosages; an evidence law fitted to the observed likelihoods would apply part of the loss twice). The miss
acts on the read dosage after the misread channel, in both branches. $f$ (`HOMOZYGOTE_MISS_FACTOR`) is 0: a homozygote
of the lost allele whose molecules are all lost has no molecule of the other allele left to report, and $f = 0.02$
moved nothing beyond noise on the development replays. With read classes the class factor of a configuration
multiplies $L(g)$, and a missed cell's retained reads are the set of the surviving allele, whose class factors are those
of its homozygote (dosage 0 under ALT loss, dosage 2 under REF loss): the miss branch is split out before $K_d$,
$(1-m_j)L(1)\kappa_1(c)+m_jL(0)\kappa_0(c)$ per ordered heterozygous configuration under ALT loss (likewise with
$m_jf$ at the lost allele's homozygote, and with the labels exchanged under REF loss); each adjusted factor keeps
$\sum_c\pi(c)\kappa'(c)=1$. At $m_j=0$ every value is unchanged.

The rate is not identifiable before founders exist: under any law of the site the channel only reweights the dosages
($x=(p_0+mp_1+mfp_2,(1-m)p_1,(1-mf)p_2)$ under ALT loss, the mirror image under REF loss), which an ordinary site with law $x$ reproduces exactly, and a cross is not
in Hardy-Weinberg equilibrium. Discovery, local selection, assembly, the calibration and the first painting therefore
keep $m=0$. $m_j$ is estimated after the painting from held-out copying structure ([fr09](refit.md#fr09)), and from
the founder refit on every scoring route reads the contig's likelihoods through one view (`MissedLikelihoods`: each
gather returns $L_m$): the refit's tables and histogram, the repaint (scalar emissions, the read-state site factors,
the release posteriors), pedigree preparation and family phase (own evidence, transmission passages, release kernels;
the site-error rewrite of systematic sites passes the channel again, and the site-error fit scores both of its
hypotheses under the same loss law).

Implementation: [science/shared/observation.py](../../haplotype_reconstruction/science/shared/observation.py),
[stages/refit/records.py](../../haplotype_reconstruction/stages/refit/records.py) (`missed_evidence`).

Parameters by name: `HOMOZYGOTE_MISS_FACTOR`. Values, units and current rationale are in the
[generated parameter reference](../reference/parameters.md).

Cost and scope: O(1) per gathered cell; nothing at sites with $m=0$ (a contig without such a site keeps its source).

<a id="ux01"></a>
## ux01 The unexplained copy

A sample copy that copies no row of the panel a stage holds draws its allele at a site from the cohort: ALT with the
site's cohort ALT allele frequency $f=q(2)+q(1)/2$, from the same leave-one-out law $q$ that the cell redraw uses. In
discovery, the pilot and local selection, two unexplained copies of one sample draw the genotype from $q$ itself, so a
wholly unexplained sample is a random member of the cohort, the null against which the centred scores are measured.
The painting reads the copy level only: one vector per site, the mean over samples of the evidence's leave-one-out
ALT frequency, from which each BACKGROUND track draws independently (at a sparse site a sample's own leave-one-out
value can differ from that mean by much more than 1/N); its final paintings' cell redraw keeps its own cohort, the
held-out reference prediction. One law is read at three levels:

| Object | What reads the law |
|---|---|
| a cell | a redrawn genotype, at the outlier rate $\epsilon$ (above) |
| a sample copy no row explains | each of its alleles; a known allele $h$ beside one unexplained copy has likelihood $(1-f)L'(h)+fL'(h+1)$, two unexplained copies $q\cdot L'$ |
| a founder row | each of its alleles, with the sites' frequency averaged over samples: a row costs $-\sum_l\log P_l(\text{allele})$ and an unordered panel of K rows the sum of its rows minus $\log K!$ (the codes of panels: discovery's cavity set code, local selection's description and its context-free fit; the cavity score's predictive founder field keeps its flat prior) |

A founder row and an unexplained copy are the same object, a haplotype the panel does or does not yet hold, so they
read one law. A founder then pays for its alleles once where every unexplained carrier copy would pay for the same
alleles again: in the limit of hard observations and one law for both, a row pays for itself from two carrier copies
on, at any allele frequency (a limiting intuition: soft or missing evidence, leave-one-out laws that differ between
samples, path and state odds, the K prior and the frequency prior all move the threshold). A row's law is the
mean of the samples' laws over the samples the stage scores. An allele of a row that no observed carrier bears on is
priced at the cohort's more frequent allele, whatever value a fit left there: a profile penalty of the completed row
(the marginal would charge nothing; the mode costs at most $\log 2$ per such site), and the panel's code is that of
K independent draws, not conditioned on the draws being distinct. Discovery's panel score and the selection bank and
objective read this one founder prior ([di10](discovery.md#di10), [ls03](selection.md#ls03)).

No cell cost is capped at the cost of two unexplained copies (only numerical floors apply: a genotype likelihood
below 1e-300 is taken as 1e-300, which the cell redraw keeps far away in production). Such a cap, under the cohort
law, removes the evidence of confident cells wherever the cohort is nearly fixed (on a constructed block it
left 497 of 800 alleles called, 146 of them wrong, against 800 and 0 without it). A cell's robustness is its redraw.

How a copy comes to be unexplained is a separate process in each of three forms (`science/shared/parameters.py`):

- an absent haplotype, a label of the [copying process](genetic_map.md#cp01) with stationary mass w per copy, a
  sample's two copies independent. w is not declared: it is estimated per contig from discovery's own fits, the
  Jeffreys share $\hat w = (x + 1/2)/(n + 1)$ of the x unknown copies (the observed-site-weighted fractional MAP
  unknown copies of each block's forward canonical winner, summed with `math.fsum`)
  among the n copies of samples with depth over the contig's discovered blocks (`UnexplainedCopyEstimate`, read
  from discovery's block records without decoding the panels). Discovery and the observation pilot, which run before
  any estimate exists, start from $1/(2N)$, one copy among the cohort's 2N homologues; the MAP share a fit returns
  moves by at most 40 % over w from 0.001 to 0.02 (lab436 d_proc: tc 0.0035-0.0040, ti10 0.0148-0.0177, adq
  0.019-0.026), so the start does not decide the estimate. Against simulation truth the estimate follows the true
  share of copies more than 10 % unexplained (tc 0.0026 against 0.0025, ti2 0.0052 against 0.0048, ti10 0.0172
  against 0.0154) and on read-stretch designs also absorbs read misfit (adq 0.0235 against 0.0024). The mass is read
  by discovery's fit and panel score, the
  pilot decode and local selection (whose normalised copying model holds the mass as a stationary label), and by the
  painting, whose BACKGROUND label is this copy: painting initialises its BACKGROUND destination mass w from
  discovery's contig estimate and refines it per component by MAP-EM ([pr08](painting.md#pr08)), resetting onto
  BACKGROUND with probability w and onto each founder class with (1 - w) / C, and emitting from one site vector, the
  sample mean of the leave-one-out cohort ALT frequency, each BACKGROUND track independently ([pr05](painting.md#pr05));
  the family phase reads the same label process (the pedigree reads the released classes of its reference decode
  and prices a change of class with the working map's recombination fraction, not with this process). In
  discovery's fit and the pilot decode a state pays the copy's prior odds against one of the K rows,
  $\log[(1-w)/(Kw)]$. For positive log odds the charge applies to each unknown copy at the first bin and
  every increase in unknown count. For negative log odds the magnitude applies to each known copy initially
  and every decrease in unknown count ([di04](discovery.md#di04)).
- a tract, a stretch over which a row is locally wrong for a copy while its label continues, with share `TRACT_SHARE`
  of a copy's length and mean length `TRACT_LENGTH_BP`: read by the assembly linker, and the starting point of the
  painting's panel-error chain, the same two-state process in base pairs whose share and rate each component
  estimates ([pr06](painting.md#pr06), [pr08](painting.md#pr08));
- a painting failure, a stretch over which a painted homologue is not its parent's copy, with entry rate `FAILURE_RATE`
  per Morgan of the working map and mean length `FAILURE_LENGTH` Morgans: read by the family phase.

On the standing simulated crosses, without injected stretches, every unexplained stretch of a sample copy is a panel error shared by all carriers (share of
copy-windows $10^{-5}$ to $10^{-3}$, about 1 % at 16 founder haplotypes, runs of about 25 kb), and parent-child painted
incompatibility has 0.01 to 0.035 runs per edge per Morgan of 4 to 30 kb. The declared failure values are larger than
that measured rate because the not-a-copy state also absorbs panel misfit; they were chosen on whole-pipeline runs
on known-truth designs. The tract and failure values stay declared (lab436 d_proc, lab444 D-proc(b)):
- `TRACT_SHARE = 0.001` and `TRACT_LENGTH_BP = 20000.0` give invariant top-1 gap-1 linkage across 24 real L1+L2 batches (`0/24` changes across `0.1x`–`3x` share and `0.1x`–`10x` length, mean `0.99283`, mean beam Jaccard $\ge 0.987$) while protecting 5 % 20 kb panel-row error-tract linkage (`s = 0` loses `-7.61 pp` on `core` and `-5.45 pp` on `h_var_map`), whereas the linker's marginal log-likelihood fails identifiability (collapsing to `s = 0` on clean crosses and `L = 2 kb` on realistic crosses);
- `FAILURE_RATE = 0.2` / M and `FAILURE_LENGTH = 0.0025` M give stationary occupancy `0.0005` (`0.5 * RELEASE_ERROR`) at the Pareto knee across 10 designs and 2 false-pedigree-edge stress tests (raising rate cuts low-depth call rate `-5.2%` to `-20.0%`; shortening length causes `257x`–`493x` false-edge error spikes on `core_false_edges`; lengthening inflates `adq` errors by `+955`; both 2-pass empirical `V == 2` estimation and painting-fidelity transfer fail falsification).

Two shared fallback priors stay declared alongside them (lab444 A-misc): `UNIFORM_HOMOZYGOTE = 0.25` is strictly the uniform $f = 1/2$ API/unit-test fallback in `cohort_law` when `cohort=None` (never reached in production, where evidence populates Dirichlet-smoothed leave-one-out frequencies); and `UNKNOWN_ALLELE_PRIOR = 0.5` is the minimax MNAR-safe Bernoulli(1/2) predictive prior for uncalled (`-1`) founder alleles in shared pair-code emissions (`science/shared/emissions.py`, `founder_gate`, `pilot`), where substituting site cohort frequency `q` fails against truth on 2,438 uncalled founder cells across 3 runs (uncalled alleles at skewed sites are 4x–11x enriched for the minor allele, worsening allele NLL on 2/3 runs and halving the tightest Join margin `3.93 -> 1.70` nats). The painting needs the mass and the law together: the cohort law alone, on a BACKGROUND
label of mass 1/S (0.11 at eight founders), withheld true parent edges.

Implementation: [science/shared/emissions.py](../../haplotype_reconstruction/science/shared/emissions.py), [science/shared/misfit.py](../../haplotype_reconstruction/science/shared/misfit.py), [science/shared/parameters.py](../../haplotype_reconstruction/science/shared/parameters.py).

Parameters by name: `TRACT_SHARE`, `TRACT_LENGTH_BP`, `FAILURE_RATE`, `FAILURE_LENGTH`, `UNIFORM_HOMOZYGOTE`, `UNKNOWN_ALLELE_PRIOR`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L) per block for the law's tables; the codes are O(K L).

## Observation pilot

The observation pilot estimates, before relatedness and every discovery, the run's outlier rate: the probability that a
cell follows the cohort-draw branch of the observation model. Because it runs before relatedness, it partitions each
analysed contig's discovery blocks dynamically on its **configured map** (`partition_blocks` over `positions`,
`site_information`, `discovery_sites`, and the configured genetic map; the pilot identities bind every analysed
contig's evidence and configured map), selects a fixed hashed subset of pilot blocks in proportion to each contig's
block count, and fits the real discovery block search on them. N is samples, L sites, U pilot units (sample
blocks) and G the rate grid. Every consumer (relatedness, discovery, local selection, assembly) binds the product's
identity and reads its rate. The rate is a strict-fit discordance rate, conditional on the fitted rows, not a property
of the data.

Discovery, local selection and assembly apply the shared observation law on the scale of the evidence likelihoods.
The run maximum takes precedence when rounded counts exceed it. Allocate slots above the feasible
contig minima proportionally to remaining requests by largest remainder, breaking exact ties by
contig name. When even the minima exceed the maximum, apportion the available slots over the minima.
Within each contig select the smallest keyed block hashes.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md),
[record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="ob01"></a>
## ob01 Strict fits and the one-rate estimate

Fit each pilot block at the strict outlier rate. In each Morgan bin, compute the
best path score through each possible unordered state using forward and backward
maxima. Switching one copy pays the edge's [copying cost](genetic_map.md#cp01) and
switching two pays twice that cost. Assign weights proportional to the exponential
of four times the score difference from the best state, ignoring scaled differences
at or below −40. Unknown states share the normaliser but add no known-state evidence.
For every candidate outlier rate e, sum the known-state weighted log likelihoods
`log[(1 − e) P + e B]`, with predictive likelihood P and cohort likelihood B.
Round the sum of known-state weights over observed cells to the nearest integer
for the diagnostic count. This gives one unit per sample block. A `(sample,
block)` unit enters the two-level diagnostic when its observed known-state cell count meets the adaptive per-block
threshold `unit_cell_threshold(L_b) = min(minimum_unit_cells, max(minimum_unit_cells_floor, L_b // 2))` for a block
with $L_b$ discovery sites, so sparse information-floored blocks retain unit survival while tiny fragments stay
excluded. Interpolate each local maximum using a parabola between its neighbours
on the log-rate grid. Combine competing peaks within 30 nats by averaging log rates
with weights proportional to their likelihoods. The working rate is
at least 0.5 / cells (a numerical regulariser). A maximum on the grid's lower bound is a legitimate near-zero, published
`rate_at_floor`; on the upper bound it is censored (the rate is at least that), published `rate_censored`. The raw grid
maximum is published beside the refined rate, and a two-level fit (a share of units at a second rate) as a diagnostic
only. Both diagnostic rates describe the scored grid pair. Its floor uses cells in retained
units and is reported separately. The decoder marginalises founder alleles marked as lacking
carrier support. The rate never feeds back into the strict fits. Without a decoded cell the strict rate stands (`estimated`
false). The strict rate (`strict_outlier_rate = 1e-6`) and grid (`grid_low = 1e-7`, `grid_high = 0.3`, `grid_points = 31`) stay declared (lab444 A-misc): `1e-9`, `1e-7` and `1e-6` yield identical fits on 4/5 runs while `>= 1e-5` leaks discordance (`+2.1x`–`+40x`); 11/12 saved runs peak strictly interior (`indices 12..24/30`, max `1.61e-2`, 19x below `0.3`), `0.5/cells` dominates `1e-7` on ultra-clean `core`, zero known-state cells survive strict decoding at `true_eps = 0.35`, and 31-point parabolic refinement tracks a 401-point continuous MLE within `-1.6%` to `-7.6%` (`< 0.08` nats in log rate).

Implementation: [science/observation/run.py](../../haplotype_reconstruction/science/observation/run.py),
[science/observation/pilot.py](../../haplotype_reconstruction/science/observation/pilot.py),
[science/observation/estimate.py](../../haplotype_reconstruction/science/observation/estimate.py),
[stages/observation/tasks.py](../../haplotype_reconstruction/stages/observation/tasks.py).

Parameters by name: `allele_misread`, `strict_outlier_rate`, `minimum_unit_cells`, `minimum_unit_cells_floor`,
`grid_low`, `grid_high`, `grid_points`, `pilot_share`, `minimum_run_blocks`, `maximum_run_blocks`. Values, units and
current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: the fits are discovery block searches at one rate, independent tasks; O(N L G) per block for the
decode and O(U G) for the estimate.
