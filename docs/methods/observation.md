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

## Observation pilot

The observation pilot estimates, before relatedness and every discovery, the run's outlier rate: the probability that a
cell follows the cohort-draw branch of the observation model. It fits the real discovery block search
on a fixed, hashed selection of pilot blocks of every analysed contig. N is samples, L sites, U pilot units (sample
blocks) and G the rate grid. Every consumer (relatedness, discovery, local selection, assembly) binds the product's
identity and reads its rate. The rate is a strict-fit discordance rate, conditional on the fitted rows, not a property
of the data.

Discovery, local selection and assembly apply the shared observation law on the scale of the evidence likelihoods. A
scale chosen by held-out prediction on the pilot blocks was built and tested in 4.21 and removed by the owner's
decision of 16 November 2026: on simulations with known truth the held-out criterion preferred a scale of 2 where the
truth preferred 1, and a sound criterion (each candidate scale judged on the whole assembly) would cost about
+115-125 % of pipeline runtime.

The sections below identify semantic units, not separately configurable pipeline steps. [Outputs](../user/outputs.md),
[record contracts](../reference/records.md) and [costs](../developer/costs.md) describe their public boundaries.

<a id="ob01"></a>
## ob01 Strict fits and the one-rate estimate

Fit every pilot block with all cells at the strict outlier rate, decode each sample's Viterbi path under discovery's
binned switching model (a change between bins at the [copying process](genetic_map.md#cp01)'s cost, without the path
divisor of the fit), and on the decoded known-state cells of each sample block sum log[(1 - e) P + e B] over the
rate grid (P the decoded state's likelihood against the misread projection of the raw GLs, B the raw cohort likelihood), one unit per sample block. The
run's rate is the maximum of the units' sum, refined between the grid maximum's neighbours by the vertex in log e of
the parabola through the three grid points (clipped to the neighbours' bracket; ties to the smaller rate), at least
0.5 / cells (a numerical regulariser). A maximum on the grid's lower bound is a legitimate near-zero, published
`rate_at_floor`; on the upper bound it is censored (the rate is at least that), published `rate_censored`. The raw grid
maximum is published beside the refined rate, and a two-level fit (a share of units at a second rate) as a diagnostic
only. The rate never feeds back into the strict fits. Without a decoded cell the strict rate stands (`estimated`
false).

Implementation: [science/observation/run.py](../../haplotype_reconstruction/science/observation/run.py),
[science/observation/pilot.py](../../haplotype_reconstruction/science/observation/pilot.py),
[science/observation/estimate.py](../../haplotype_reconstruction/science/observation/estimate.py),
[stages/observation/tasks.py](../../haplotype_reconstruction/stages/observation/tasks.py).

Parameters by name: `allele_misread`, `strict_outlier_rate`, `grid_low`, `grid_high`, `grid_points`, `pilot_share`,
`minimum_run_blocks`, `maximum_run_blocks`. Values, units and current rationale are in the
[generated parameter reference](../reference/parameters.md).

Cost and scope: the fits are discovery block searches at one rate, independent tasks; O(N L G) per block for the
decode and O(U G) for the estimate.
