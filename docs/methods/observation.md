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

How a copy comes to be unexplained is a separate, declared process in each of three forms
(`science/shared/parameters.py`):

- an absent haplotype, a label of the [copying process](genetic_map.md#cp01) with stationary mass
  `UNEXPLAINED_COPY_MASS` per copy, a sample's two copies independent: read by discovery's fit and panel score, the
  pilot decode and local selection (whose normalised copying model holds the mass as a stationary label), and by the
  painting, whose BACKGROUND label is this copy: the copying process resets onto it with probability w and onto each
  founder class with (1 - w) / C, and it emits from one site vector, the sample mean of the leave-one-out cohort ALT
  frequency, each BACKGROUND track independently ([pr05](painting.md#pr05)); the
  pedigree's source chains and the family phase read the same label process. In
  discovery's fit and the pilot decode a state pays the copy's prior odds against one of the K rows,
  $\log[(1-w)/(Kw)]$, for each unknown copy it holds at the first bin and for each one it adds at a change (a path
  penalty derived from $w$, not the exact per-copy process: [di04](discovery.md#di04));
- a tract, a stretch over which a row is locally wrong for a copy while its label continues, with share `TRACT_SHARE`
  of a copy's length and mean length `TRACT_LENGTH_BP`: read by the assembly linker, and the starting point of the
  painting's panel-error chain, the same two-state process in base pairs whose share and rate each component
  estimates ([pr06](painting.md#pr06), [pr08](painting.md#pr08));
- a painting failure, a stretch over which a painted homologue is not its relative's, with entry rate `FAILURE_RATE`
  per Morgan of the working map and mean length `FAILURE_LENGTH` Morgans: read by the pedigree's relationship model,
  its parent scoring (each candidate's transmitted law, with the painting's estimated tract chain,
  [ps06](pedigree.md#ps06)) and the family phase.

On the standing simulated crosses, without injected stretches, every unexplained stretch of a sample copy is a panel error shared by all carriers (share of
copy-windows $10^{-5}$ to $10^{-3}$, about 1 % at 16 founder haplotypes, runs of about 25 kb), and parent-child painted
incompatibility has 0.01 to 0.035 runs per edge per Morgan of 4 to 30 kb. The declared failure values are larger than
that measured rate because the not-a-copy state also absorbs panel misfit; they were chosen on whole-pipeline runs
on known-truth designs. The painting needs the mass and the law together: the cohort law alone, on a BACKGROUND
label of mass 1/S (0.11 at eight founders), withheld true parent edges.

Implementation: [science/shared/misfit.py](../../haplotype_reconstruction/science/shared/misfit.py), [science/shared/parameters.py](../../haplotype_reconstruction/science/shared/parameters.py).

Parameters by name: `UNEXPLAINED_COPY_MASS`, `TRACT_SHARE`, `TRACT_LENGTH_BP`, `FAILURE_RATE`, `FAILURE_LENGTH`. Values, units and current rationale are in the [generated parameter reference](../reference/parameters.md).

Cost and scope: O(N L) per block for the law's tables; the codes are O(K L).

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
divisor of the fit; an unknown copy under [the unexplained copy](#ux01)'s law, two of them the cohort genotype law,
and its prior odds against a row where it enters), and on the decoded known-state cells of each sample block sum log[(1 - e) P + e B] over the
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
