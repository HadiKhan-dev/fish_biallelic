# Local founder discovery and selection

Use Haploom to infer which haplotype sequences explain the observed
allele depths in each marker block. The result includes a local row
count, candidate panels, frequencies, released alleles and uncertainty.
A repeated recombinant can need its own row. Conversely, several
founders can share one local sequence. A row count alone cannot tell
you how many biological founders were in the cross.

## Run the small example

From the checkout root, use the [Linux Python environment](haploom.md#generate-a-cross-and-evaluate-predictions)
and a new output directory. The [example configuration](examples/observed.toml)
reads a [synthetic VCF](examples/observed.vcf) and a [partial map](examples/cross-map.tsv).
It needs no cluster services. Use `--cores 1` if only one CPU is available.

```sh
bin/haploom run docs/examples/observed.toml --output local-study --stop-after discovery --cores 2 --memory-limit 2GiB
bin/haploom status local-study --json
```

The first command writes a JSON receipt to standard output. Check for
`"stage": "discovery"` and `"state": "complete"`. Under `discovery`, each
chromosome's `output` names its own table directory. The top-level
`output` names the depth reports. Use `quality` and `relatedness` for the
other table locations. A completed command exits with status 0.

The three samples are ordered s03, s01, s02. After the
[variant reader and QC](haploom-execution.md#use-a-file-and-a-working-map),
chr2 has two retained SNPs and chr1 has four. Discovery uses one marker
on chr2 and two on chr1. On chr1 the local `sites.tsv` gives
`retained_index` 1 and 3. Match them to `kept_index` in the chr1 quality
table `markers.tsv` to recover **20 and 850 bp**. The marker at 250 bp
has GT but no AD. It supplies no founder evidence. With so little
information even a fitted block can have every allele withheld.

For a larger synthetic cross, run the [paired-read simulation](examples/simulator.toml)
directly through the same analysis. It generates 80 samples and 1,000
markers on each of x and y. Choose a fresh directory for this command.

```sh
bin/haploom run docs/examples/simulator.toml --output simulated-panels --stop-after discovery --cores 2 --memory-limit 2GiB
```

Keep the simulation's truth directory private. To analyze an existing
draw, supply its public package directory in place of the TOML. See
[the public file requirements](haploom-execution.md#a-reproducible-observation-run).
The inference needs allele depths, ordered identifiers and working map
settings. No pedigree, sex or generation labels enter the fit.

## Choose discovery block size

The default target is **0.25 cM**. For narrower blocks, add the following
to a run TOML before starting the experiment.

```toml
[discovery]
target_cm = 0.1
```

The value is a positive distance in centimorgans. The target controls
the same partitioner in the pilot and in discovery. The pilot uses the
configured map. Discovery uses the adopted working map, so its cuts
can move. The information requirement and the four to 800 discovery
sites per block stay the same. A chromosome with fewer than four
usable markers keeps its short span. Uncovered positions provide no
founder evidence.

Assembly joins the resulting blocks. Its first level can span a longer
interval when each input block is wider. Within-block likelihoods still
use the physical marker evidence and internal map distances. The 0.1 cM
transfer resolution within a block stays fixed for either target. Subsequent
levels follow the children and available support.

The public `inference.toml` records the effective choice. Check
`target_cm`, `blocks`, `mean_span_cm` and `max_span_cm` in each chromosome's
discovery receipt. `span_cm` in `blocks.tsv` is the genetic distance from
the first to the last projected discovery marker on the fitted working
map. Uncovered blocks have no length in this summary. A mapped plateau
has length zero. The cut criterion also considers neighboring half gaps
so the realized marker span can differ from its target. Resume
keeps this choice. To change it, use a new run directory. The direct
Python functions `haploom.local.pilot` and `haploom.local.discover`
accept the same `target_cm` keyword.

## Repeated observations across libraries

Haploom compares both signed allele depths, including missingness, on
every admitted marker of every configured chromosome. The first stripe
that separates all columns ends the comparison. Otherwise it continues
to the last marker. A shard sees the same frozen public observations
and the same profile decision as a joint run. The recorded index points
to an observation, without assigning biological identity.

Identical counts on a short scaffold can occur by chance. To decide
whether to count a complete repeat once in QC and discovery, consider
two independent Poisson counts that both equal x. Conditional on their
total, the log evidence for an equal split is

    I(x) = −log[choose(2x, x) / 4ˣ].

Sum I(REF) + I(ALT) − I(depth) over complete cells for the allele
contrast conditional on depth. Add the sum of I(depth), capped by the
surprise of the entire depth pattern among other distinct profiles.
With m distinct count profiles, if k of them share that depth pattern,
the cap is log[(m−1)/(k−1)]. A unique pattern has no cap. This reduces
the evidence from a common prescribed depth schedule.

The working comparison price is log[1 + m(m+1)/(2 × 0.05)] nats.
It counts possible profile pairs, including self matches, with the
same risk budget as partial overlap. Adding copies leaves the price
unchanged. This model assumes stochastic sampling. It cannot establish
identity for an unobserved batch with both prescribed depths and
prescribed alleles. When evidence is weak, QC retains separate columns.
The [family fit](haploom-execution.md#family-profiles) also asks whether
the observations distinguish independent transmissions.

### Estimating overlap

Use up to 2,048 evenly spaced markers before site selection. Keep measured
zero depth and omit incomplete observations. For the common markers of
two depth profiles x and y with totals n and m, let H be the mean of the
two within-library collision probabilities. For x, divide the sum of
x(x−1) by n(n−1). If c draws were shared and the remaining draws were
independent with common marker probabilities p,

    E[sum(x y) − n m H] = c (1 − sum(p²)).

H estimates the collision probability on the right. Different capture
distributions shift the numerator downwards. Suppress weak coincidences
using a working residual-variance deviance and a charge of log(1 + number
of profile pairs) nats. The measured lag curve reduces the effective
number of observations in both checks. A short probe has limited power.
Partial overlap can also go undetected when independent reads
come from a different capture design. The between-library contrast in
capture can grow faster with depth than the covariance from shared
reads. Additional depth need not resolve that ambiguity.

Matching depths alone can occur by design. Condition on the two depths
and pooled ALT count at each marker. At equal allele probabilities,
the first ALT count has a central hypergeometric distribution. Favor
small standardized deviations z from its mean using 1/(1 + odds z²/2).
The odds come from the estimated fraction 2c/(n+m), resolved to one
pooled read. This form averages an exponential penalty over an
exponential distribution of precisions.

Restore just enough of the more heavily affected tail to balance the
first moments removed on the two sides of the mean. Normalize on the
attainable tables. The resulting distribution has the same mean and its
ratio to the original is unimodal. Consequently, transferring probability
from both tails towards the center can only lower the expectation of any
convex function. Independent binomial observations with unequal allele
probabilities tilt the original law by an exponential in the first ALT
count. This exponential is convex, so the mean evidence ratio under
independence is at most one even when the libraries have different error
rates. With only one or two possible tables there is no evidence of
sharing from that marker.

Let E be the combined allele evidence ratio and Aᵢ the total overlap
proposed by depth alone for library i, divided by its probe depth.
Limit each overlap by the common REF and ALT counts. Multiply the
proposal by max(0, 1 − B/E), where B is the largest of 1, Aᵢ/(4δ)
and Aⱼ/(4δ). The target δ = 0.05 limits **mean weight loss** under
the independent sampling model. The multiplier is bounded by E/(4B).
Summing the resulting expected fractions for i gives the bound δ.
This calculation assumes independent markers, conditional on depths.
Fitted lag adjustments, selection and unmodelled artefacts make this a
working bound. It gives no guarantee for a particular pair or library.

### How overlap affects the fit

The diagonal of C contains probe depths d. The off-diagonal terms are
supported shared counts. Fit weights between zero and one by projected
iteration on 2 dᵀw − wᵀCw. Scaling the update by the row sums of C
bounds the curvature because the row-sum diagonal minus C is a graph
Laplacian. No matrix inverse is needed. An equal-depth group of m
profiles with common overlap fraction r contributes m/(1+(m−1)r) units.
A smaller measurement fully contained in another can receive zero.
The estimated pair matrix need not be positive semidefinite. The
relative residual checks stationarity. At most 512 iterations are used,
including for nearly singular arrangements.

The copying model first sums over each library's possible histories.
The cohort score uses the sum of wᵢ log Lᵢ for these marginal likelihoods.
The same weights enter frequency updates, dosage frequencies, marker
votes, depth evidence, carrier support, allele contrasts and calibration.
Phase proposals weight marker contacts, conflicting-site votes, expected
copies and each library's marginal score on that same scale. Local
selection during assembly receives the measurement weights as well.
Within-library posterior paths retain their original read likelihood.
Libraries connected by supported overlap stay together in validation
and leave the dosage background and bias prediction together. Read
calibration, screening and the overlap estimate are fixed during that
split. This is a composite likelihood. Separately sequenced libraries
from one individual can supply new read information. Treating them as
separate genotype draws can still overstate the biological evidence.
The measurement groups make no pedigree claim.

In `libraries.tsv`, `profile_index` identifies the representative and
`measurement_group` identifies the joint exclusion. `evidence_weight`
divides the profile weight equally among exact copies for display.
`clean_weight` has a separate role in the informative read-count law.
In `markers.tsv`, `depth` and `observed_samples` count the original
observations. `effective_depth` and `effective_samples` give the support
for inference. The chromosome summary records the number of profiles,
effective total weight, probe size, credited pairs, iterations and
residual. Only the per-library results and small summaries persist.

## How much to trust a marker

A recurrent sequencing error can look like a new founder that differs
from a genuine founder at just one marker. Haploom estimates the
reliability of the read evidence before searching over founder counts.
It uses the same calculation at every depth, with no assumed number
of founders.

At a marker, let M be the ordinary probability of a library's counts.
Average the three calibrated genotype likelihoods using the pooled
dosage distribution. For the alternative U, the ALT read fraction is
unknown. Integrating a binomial observation with a Beta(½,½) prior
gives U proportional to B(ALT + ½, REF + ½) / π. The same binomial
coefficient cancels in the comparison. Both likelihoods use the
absolute count scale. For a library of clean weight w, the ratio used
to assess the marker is (1 − w) + w M/U. A missing or excluded library
supplies a factor of one.

At an affected marker, the chance e of the alternative read process
has a Beta(½,½) prior. Raise each conditional library likelihood to
its measurement weight, multiply and integrate over that fraction. Fit the prevalence of
affected markers once per retained chromosome, with a Beta(1,2)
prior that contributes one clean observation. The prevalence is
independent of tile boundaries and the discovery target. Related
libraries and linked markers can make the apparent support stronger
than the independent likelihood suggests.

Each library uses the predictive mean of e after omitting its measurement
group's direct factors. For the recipient's count likelihood M, use dosage
frequencies fitted without that group. If the predicted fraction
is r, the background share is r U / ((1 − r) M + r U). Only the
remaining share supports a particular read orientation. The relative
support for candidate sequences changes continuously. With one read
and balanced dosages, either allele has probability one half under
both hypotheses. Such a site cannot identify its own error rate.

During sample holdout, the training rows alone supply the pooled
dosage distribution, the individual training exclusions and the
marker votes. The fitted chromosome incidence, read parameters, site
list and library quality decisions remain fixed upstream. Direct
numerical callers providing already transformed likelihoods must
ensure their inputs allow any claimed holdout. The managed raw-count
reader can reconstruct the training evidence.

## Choose the outlier probability

The automatic pilot estimates the probability that a sample's genotype
at a site is redrawn from the cohort background. This also applies when
only one of the two copies has a named donor. Sequencing error, the probability that a homologue
is missing from the panel, and this genotype outlier rate describe
different events. A fitted rate measures predictive disagreement with
the panel. Missing donors, related samples and systematic read errors
can all raise it. Interpreting the estimate as the fraction of actual
redraws requires a well specified panel and observation model.

1. Haploom uses the configured map to sample blocks across the
   [included chromosomes](haploom-execution.md#choose-chromosomes).
   It includes every block for runs of up to 256 blocks. For larger
   runs, it takes at least 256, targeting one percent of blocks and
   four per chromosome subject to a 512-block ceiling. Physical block
   midpoints and chromosome names determine which blocks enter.
   Within each selected block, it aims to set aside a fifth of the
   active measurement weight. Identical or reversed depth profiles and
   overlapping groups stay together. With only one group there is no
   independent split.
2. A strict fit on the remaining samples predicts the centre of a
   validation sample's block from its ends and the ends from its centre.
   This fit uses a working redraw rate of one in a million, so
   observations in the test region cannot set their own training rate.
   It starts with one absent copy among the training homologues. The
   dosage background is estimated again using just those libraries.
   Where a read reach was estimated, nearby observations within that
   reach are excluded from the prediction, including their depths.
   A held cell contributes only when that library retains some
   independent context and the prediction changes with the rate.
   With no informative cells the pilot reports an unestimated rate.
3. Haploom considers two explanations for each validation sample in a
   block. The dictionary can predict that stretch with occasional
   genotype redraws, or the cohort alone can explain the whole
   stretch. The pilot gives these possibilities equal starting weight.
   It multiplies the probabilities of the observed cells within each
   explanation before averaging. A stretch poorly represented by the
   dictionary then has less influence on the rate. Very short stretches
   can give little evidence about which explanation applies.
4. One rate is pooled across the pilot. Family inference uses all
   configured chromosomes. The [early map estimate](haploom-execution.md#conditional-relatedness-and-working-map)
   can adjust the fallback rate when `genetic_map.rate_estimate = "adopt"`.
   Local discovery uses the resulting working distances for uncovered
   chromosomes and tails. Supplied intervals, including plateaus, stay
   fixed. If the rate stays fixed, both discovery and assembly use
   the distances that QC accumulated between retained markers. An
   adopted rate can move block boundaries or change internal distances.

Inspect `relatedness.pilot_source`, `relatedness.pilot_outlier`,
`relatedness.pilot_estimated`, `relatedness.pilot_informative` and
`relatedness.working_rate_cm_per_mb` in the run receipt. The family
`summary.json` has a `pilot` object. For source `discovery`, check
`estimated`, `informative`, `known_mass`, `raw_rate`, `floor`,
`at_lower_bound` and `censored`. The pilot adds up the probability of
two named copies over informative cells to obtain `known_mass`. A redraw
replaces the whole genotype, so even one named partner can provide
information. Two absent copies already have the cohort law.

Haploom fits the log odds of a redraw. A normal penalty uses the mean
and variance of a uniform distribution over the tested log odds, from
probability 0.0000001 to 0.3. The penalty at either boundary is only
1.5 nats. Several observations from very few stretches can still put the
estimate at a boundary. Check support across sample-blocks as well as
the cell count, especially on short regions with long reads. Without
information, `estimated` is false and the working
rate is the midpoint in log odds (about 0.000207). Sparse estimates can
depend strongly on this range. Haploom evaluates the likelihood and
slope at 31 rates and compares the endpoints and interior peaks of a
continuous cubic interpolation. The data-only `raw_rate` and its boundary
flags describe the same calculation without the penalty. The
`floor` reports the resolution of half an event per informative set
(capped at 0.3). It does not set the working rate. Censoring
means that this unregularized profile reaches its upper limit. The two-rate diagnostic, when available, leaves the pooled
rate unchanged. The whole-stretch comparison applies only during
estimation. Family and discovery fits use the resulting cell rate.

To compare a supplied rate on the same upstream evidence, copy through
quality before the pilot and family fit. The example fixes a probability
of 0.001. Choose a value in [0, 1] for your own study.

```sh
bin/haploom copy local-study --through quality --output fixed-rate --cores 1 --memory-limit 2GiB
bin/haploom run fixed-rate --stop-after discovery --outlier-rate 0.001 --cores 2 --memory-limit 2GiB
```

The receipt now reports `pilot_source` as `supplied`. On resume, omit
`--outlier-rate` to keep the saved value. A conflicting value raises an
error. A saved automatic pilot also binds the included chromosomes.

## Read the fitted panels

The local and assembly checkpoints store signed log odds for each allele
and for its orientation. The Python probability properties and the
reported tables are for reading the result. A displayed probability may
round to zero or one even when both alleles remain possible. The copying
model, feedback and repair use the underlying log odds in both orientations.
Start from a new discovery checkpoint when changing from the older
probability-only development format.

The [Python reader](../haploom/local_stage.py) verifies a completed
chromosome without rerunning the fit. Run this in a fresh interpreter
from the checkout after the small example.

```python
from haploom.bootstrap import configure
configure()

from haploom.local_stage import panels
from haploom.quality_stage import assessment
from haploom.resources import NodeBudget

budget = NodeBudget.application(1, "2GiB")
with assessment("local-study", "chr1", budget=budget) as (qc, reader):
    positions = qc.positions_bp[qc.kept]

with panels("local-study", "chr1", budget=budget) as result:
    print(result.exposure, result.mass, result.calibration.sites)
    for block in result.blocks:
        print(block.start, block.stop, positions[block.indices].tolist())
        fit = block.selected
        if fit is None or not fit.search.candidates:
            continue
        print(fit.calls.tolist(), fit.marginal_alt().tolist())
        print(fit.search.tied, fit.search.stop, fit.search.omitted)
        for candidate in fit.search.candidates:
            print(len(candidate.panel), candidate.objective, candidate.converged)
```

Keep the fit inside the context for budgeted use. The caller owns
arrays retained after it closes, such as the small position vector
above. To start a managed run from Python use
[`haploom.api.run`](../haploom/api.py) with `stop_after="discovery"`.
The optional Python argument for the outlier probability is `outlier_rate`.

Each chromosome has seven tab-separated tables and a summary. Indices
start at zero. Base positions start at one. Preserve leading zeros when
reading strings of alleles or flags. A blank numeric field means the
quantity is unavailable.

| File | What to inspect |
| --- | --- |
| `blocks.tsv` | One row per block and stage, `initial` or `selected`. The retained interval includes `start` and excludes `stop`. Check `projected`, `span_cm`, `status`, active samples, row count, calls, withheld cells, ties and margins. |
| `sites.tsv` | Join `block` and `column` to the retained index. Inspect the two orientation probabilities and the selected site failure weight. |
| `candidates.tsv` | Candidate zero represents a fitted block at this stage. Inspect its components in natural log units, origin, convergence, ties, `distinguishable`, `observation_modes` and `profile_gain_nats`. A rejected candidate retains its fit and separation margin with a blank objective. |
| `rows.tsv` | Each candidate's local row index, frequency conditional on a named copy, proposed binary sequence and the loss and relative-phase ambiguity masks. A blank mask means unevaluated. |
| `alleles.tsv` | One cell per representative founder and projected column. A call of 0 means REF, 1 means ALT and −1 means withheld. Inspect agreement, supporters, favourable carrier mass and confidence. |
| `samples.tsv` | Sample indices follow the input order. Check `has_depth` before interpreting the maximum number of unexplained slots. Without depth both slots are unknown. |
| `omissions.tsv` | Counts from recorded screens. These cover some of the proposals the search skipped. Others can also give better explanations. |
| `summary.json` | Projected and retained widths, unexplained copies and exposure, plus held sample-site observations, informative sites and the estimated rate of a founder allele redraw. |

A block with no usable evidence is `uncovered`. An `unresolved` search
has no candidate. A `fitted` block has a proposed dictionary. In
`blocks.tsv`, `founders` counts its latent rows. Subtract
`rows_without_calls` to count rows with at least one released allele.
The pooled counts are `founder_rows` and `rows_without_calls`. A row
can explain a single sample's reads while lacking the carrier evidence
for any released call. Inspect `alleles.tsv` for usable sequence.
A founder number has meaning only within its candidate, block and stage.

Review `discovery_ambiguity` in the `run` or `report` receipt for
pooled counts on exactly the requested chromosomes. Each stage reports
competitors, ties, disagreement, omissions, stops and the number of
finite score margins. A median of the pooled margins can differ from a
median of the chromosome medians. Each chromosome's `summary.json`
includes its own `ambiguity` counts and definitions. The count
`rejected_candidates` covers the retained profiles that failed separation.
`rejected_leaders` counts blocks where a profile that failed separation had an intact score
above the winning score by more than the numerical tie band. In those
blocks `rejected_leader_separation_nats` gives the strongest excluded
profile's separation. Competition and ties include eligible profiles
only. Scores of unretained proposals cannot be inferred from the counts.

## Interpret the evidence

[Block boundaries](../haploom/local_blocks.py) depend on genetic distance
and how much dosage information is reproducible at a marker. Imagine
drawing one active sample by its clean weight, then independently drawing
two dosages from its posterior. Haploom computes their mutual information
in nats directly. Missing reads supply the mean dosage distribution.
This gives less weight to weak or uneven evidence. It changes where
blocks end. It leaves the original likelihoods intact.

Only sites with at least five reads across
complete AD pairs enter discovery. The retained interval can span
additional sites. A cut gives each neighboring block a share of the gap
between markers. The default 0.25 cM target corresponds to about a 1% chance
of at least one redraw across two homologues at the working rate. The
partition also aims for 25 nats per active sample and four discovery
sites per block, with at most 800 discovery sites. Weak evidence can
favor a longer interval. The target is a preference and both settings
can yield the same partition. For instance, take 5,000 markers spaced
0.005 cM apart with 0.05 nats of information each. Both targets yield
ten blocks of 500 markers with 2.495 cM between the end markers. At
that distance the working probability of at least one redraw on either
copy is about 9.5%. Imposing the nominal span in such a region can
produce many extra rows from poorly supported sites.

In target units, a gap of length
`d` adds `d / sqrt(4 + d²)` to each side. This is about half a short
gap and approaches one target spacing for very long gaps. The rule
keeps a marker desert from dominating the choice of block boundaries.
Marker counts break ties. The copying model still uses the full map
distance across skipped sites. Over a zero-distance interval both
ancestral labels stay fixed.

For a fixed candidate, each homologue can keep or redraw its row,
independently conditional on the panel. The working rate is two redraws
per Morgan per copy. A redraw can return to the same row. Both copies
can change across one interval. The [copying calculation](../haploom/local_copy.py)
sums over paths and allows an unexplained copy. One such copy uses the
background allele frequency. Two use the background genotype distribution.

### When markers share reads

Consider a run of twelve REF observations at depth one. If a single
molecule covered all twelve markers, it exposed just one homologue.
A second homologue carrying ALT at every marker is still plausible.

The [ordered calculation](../haploom/local_sweep.py) tracks which
homologue supplied one representative read at a marker. Between
observations it uses the [fitted overlap](../haploom/read_overlap.py)
at their physical separation. For equal unit Poisson pools with shared
rate s, one common tag has weight s and two private tags have weight
(1−s)². Conditioning on one tag at either end gives a common probability
of s / (s + (1−s)²). Multiply by the smaller depth divided by the larger
to approximate the fraction that can be paired in unequal pools.

An intervening zero may reflect base loss on a molecule that spans
both observations. Paired reads may also leave an internal gap.
Haploom uses the fitted overlap between observed ends and makes no
further inference from the intervening depths. For persistence ρ
the probability of keeping the same homologue is (1+ρ)/2. This order
can change even where the genetic map is flat. The approximation
retains only one representative tag and cannot recover read identities.

For a heterozygote with count likelihood H, the two orders have
likelihoods H(1+s) and H(1−s). The [read model](../haploom/emissions.py)
derives s from the allele counts, error, balance and dispersion.
A positive s favors a REF first copy. Where nearby high-depth markers
support [a possible extra copy](haploom-execution.md#when-several-copies-map-to-one-region),
the same calculation averages over that copy's unknown allele. The two
read orders use the same evidence for the extra copy as the dosage
calculation. Clean-library weighting and the
genotype outlier calculation attenuate this contrast once each. With
zero overlap, averaging the orders gives the ordinary dosage law.
The unit-rate formula is a working approximation at other depths.

### How panels compete

[Search](../haploom/local_search.py) explores edits, new rows, merges
and changes of phase. For example, two almost identical rows can hide
a missing partner. For a close pair `x, y` and another row `z`, search
asks which binary row `w` best preserves the dosage `x + z` when paired
with `y`. At each site it takes `x` where `x` and `y` differ and `z`
where they agree. The resulting panel still has to win on the data.

For phase changes, the search scores every eligible pair of rows with
shared carriers and at least two differing markers. It tests the two
strongest crossover proposals and three strongest sitewise swaps in
the copying model. Single-marker dosage contrasts guide some nominations.
A carrier overlap above half a sample marks a pair for consideration.
A two-nat score screens out weak crossover proposals. A separate
measure of sample transitions proposes cuts for the two largest flows
above 0.75 expected copies. Each cut needs over half a copy of flow.
A second cut needs at least 35% of the larger peak. These are heuristic
work limits for proposing moves. They can leave a better panel
unexplored and apply at every founder count.

A forward pass from equal row frequencies ranks each proposed panel.
It evaluates the path likelihood using the full block. At the last
marker in the canonical order, the two inherited labels give an
estimate of how often each row is used. On a flat genetic map these
posterior counts equal the counts for the entire path. Across a
crossover they can omit a row used near the other end of the block.
They guide the search and can affect which panels it proposes.
Growth explores distinct observation patterns. One damaged sequence
can appear different when inherited with two different partners.
Haploom fits the leading nomination at each visited count with the
same copying likelihood, frequency fit and regularization as final
selection. It uses the score with each observed pattern represented,
including the full price of each pattern. This lets growth continue
past a nomination containing damage. Otherwise a weak founder unrelated
to that damage can be missed. A pattern needs separate evidence to
qualify as a founder. Growth stops after two successive scores below
the best earlier score. It can also run out of distinct sequences or reach the
number of sampled copies or possible distinct words. A stop concerns
the proposals explored, without ruling out a better larger dictionary.

If every map interval in a block is zero, a change in row frequencies
cannot change the conditional likelihood of its earlier reads for a
given pair of founder labels. During frequency fitting the worker can
reuse that product up to the last marker, including changes of read
order. It computes the final sum anew at each frequency. It discards
the product before testing another panel. A nonzero transition anywhere
requires the full calculation.

When a further fourfold reduction of the last change would suffice
for convergence, the frequency fit can collect the allele summaries
and the expected draws together. In a single-row fit the frequency
is already fixed. The previous change only schedules computation.
The actual update and residual still determine acceptance. Continuing
the fit replaces all provisional summaries. On a constant map the
terminal occupancy already supplies the draws. A one-row model
needs no prefix cache.

The panel score combines the forward log likelihood, the sequence
probabilities, a prior on the row count, a frequency regularizer and a
correction for uncertainty about individual alleles. A conditional check
for loss of a copy can disqualify a panel. If there are K distinct rows,
the count prior is
1 / (K (K + 1)). Going from nine to ten costs about 0.201 nats for
the count itself. Specifying the added row usually costs much more.

At each marker take the measurement-weighted mean ALT frequency in the
background laws of libraries with observations on the block. For a row of L alleles let C
be the product of their frequencies. With unequal founder transmission,
this estimate can give a genuine rare sequence very little probability.
Assign the entire row probability (C + 2⁻ᴸ) / 2. This adds at most log(2)
nats to the cheaper of the two codes. Equal weights give the smallest
worst-case bound. The choice applies to the complete sequence, with no
comparison to another candidate row. Subtract log(K!) from the panel
cost because row order carries no information.
For example, with equal allele frequencies at all 627 markers,
the prior cost of a tenth row is 627 log(2) − log(10), about 432.30 nats.
A one-marker variant pays the same price as any other row under
those equal frequencies. This limits the incentive to split a founder
to explain shared read errors. Two genuinely different founders with
only one distinguishing site can also be indistinguishable in a local
fit, especially when few copies carry the distinguishing allele.

For each proposed allele, hold the other alleles and fitted frequencies
fixed and sum over copying paths with that allele set to REF and ALT.
Let z be the resulting log odds for ALT including the change in the word
prior. The log mass of both possibilities relative to the more likely one
is log(1 + exp(−|z|)). This is almost zero for a resolved allele. When
neither allele has any evidence and the prior is symmetric, it restores
log(2) nats. A repeated founder has one allele, so both copies change
together. The same rule applies at every depth.

Add these contributions within each row to the log probability of its
sequence. Order the resulting values from most negative to least negative.
For the row at rank r, add log(r) to account for row permutations, up to
the remaining cost of that row. If a row has no information it pays
nothing and cannot reduce the cost of the other rows. Holding the other
row scores fixed, this gives the minimum over all subsets. Indeed the
minimum for a given size r uses the first r values, and the successive
increments increase with rank.

The candidate table reports the signed difference from the ordinary
whole-word prior as `sequence_adjustment_nats`. Usually the adjustment
restores some of the cost of uncertain alleles. It can also remove a
permutation bonus on an unusually common word. This regularized score
uses conditional evidence with the other bits and frequencies fixed.
It does not integrate all interacting changes or provide calibrated odds
for the number of founders. Refitting a candidate can change every row.

The numerical interface can also accept a prediction F learned outside
the whole target block. It combines F with each product separately,
normalizes each over complete words and then averages the two laws.
Both retain the log(2) bound. Managed discovery uses the empirical and
uniform products alone. Managed feedback supplies candidate panels
without an outside probability table. The resulting score ranks proposed
panels. It is not a calibrated probability of the founder count.

Haploom fits frequencies iteratively for the leaders at each visited
count, their ties, proposals within ten natural log units of the leading
ranking score, and every supplied panel. Each fit starts from equal
frequencies and accounts for every redraw along the block. The search
checks whether a sequence from another candidate belongs in the best
fitted panel. The pool includes discovery nominations as well as
locally visited rows. Substitutions use the change in row cost and
one constant copying pair per sample at the fitted frequencies. The
replaced sequence leaves both partner slots. The leading nominations
compete both as replacements and as additions. The full fits use map
transitions and estimate frequencies again. The nomination budget of
2K keeps fully fitting a symmetric tie within cubic work. The report
records any further tied substitutions left untested.

An existing row can contain pieces of two different sequences.
Haploom uses the same split calculation during growth and after
fitting. It starts from the probabilities of the two row labels for
each sample, temporarily holding those labels constant within the
block. A sample can carry the proposed parent on one copy, both
copies or neither. With one copy, average its log likelihood contrast
over the other label. With two copies, the two new sequences A and B
give three possible dosage patterns, AA, AB and BB. If B has share
p, their weights are (1−p)², 2p(1−p) and p². This keeps a heterozygote
as one observation.

Start with equal shares at the marker most supportive of a split.
For each proposed pair, fit the share conditional on the current
sequences before deciding whether to edit any more markers. A half
count per child keeps both assignments possible. The five sequence
likelihoods stay fixed during the share calculation. Stop on a change
of at most 10⁻⁷ or after 128 updates. The full frequency fit has the
same stopping limits and also accelerates the updates.

Compare 00, 10, 01 and 11 at each marker. This allows both new
sequences to differ from the old one. Stop when the sequences
settle or after six sequence updates, fitting the share at the
last pair too. This nomination can stop at a local optimum or an
iteration limit. It has no separate convergence flag. Rank by the
conditional likelihood gain and the change in sequence cost. This
screen omits the frequency penalty. The full competition refits
frequencies, includes their penalty and reports convergence.

During growth the search tries up to two placements and records
omitted ties to bound the total work. The final challenge also
includes every tie with the second proposal. Splits, row additions
and substitutions compete from the same starting panel. An earlier
addition therefore cannot displace one of these split candidates
before it competes. A different placement can still rank below
the cutoff and is counted under “lower split births”.

The fitted panel can still have missed a sequence whose carriers
see different parts of the block. For up to K focal samples, the
search estimates the unassigned sequence from their reads while
averaging over the other homologue. It compares other libraries under
a shared sequence with what the cohort alone predicts. Each focal
library enters once. This supplies candidate rows. A second proposal
can change two rows together at a marker where either change alone
would hurt the fit. It averages over pairs of labels that stay fixed
throughout the block, including the possibility of an unnamed copy.
These approximations only nominate sequences. The full comparison
retains every observation, the map, read ordering and frequency fit.

Every edit competes on a complete explanation of the observations.
For example, a damaged founder may give two different patterns of
reads when inherited with two different partners. Both a proposal
with a rare extra founder and a proposal without it must have the
opportunity to explain the damage. Removing an observation pattern
before trying the edit could leave the unedited panel with an unfair
advantage. Test which rows can be named after comparing the full fits.

At each descent step, take the tied observation leaders with at least
two rows together. Compare every single-row removal from the group if the
total rows in the group fit the initial leader's row count K and
some refinement budget remains. Otherwise record the omission. For
example, two tied eight-row panels need sixteen trials in a round
with eight slots. The search records the omission for the whole group. The top removals can receive further refinement
even if they lose to their parents. Repeat only on improvement.
When a removal beats its parent the search retains the two best
removals if available. This preserves the second score for
`margin_nats` even if both panels beat the parent. Only the leading
removals receive refinement. Other trials contribute to the omission
counts. Discovery, selection and feedback use the same challenge.
The bit length of the initial K limits the number of rounds. Up to K removals in total can
receive full repairs. A tied group that would exceed the remaining
budget stops the descent with an explicit omission. These bounds keep
the search before phase comparison within O(K³ log K) work at fixed block length, sample size
and iteration limits.

Every single-row removal in an admitted round competes. To bound
its best possible score, temporarily replace each named frequency
by one in the forward sum. The unassigned weight stays fixed. Before
normalization, contributions to each terminal density are sums of
nonnegative products, so this can only increase those densities.

For a terminal pair i,j, putting back the two terminal weights
multiplies its mass by f_i f_j, at most (f_i + f_j)/2. The unassigned
multiplier is one. Let U be the terminal count for unassigned copies
and C_i the terminal counts for named rows, including both orders
under the bounding weights. Count an inactive library as two
unassigned copies for this calculation. The arithmetic mean of the
likelihood ratios over N libraries is at most (U + max C_i)/(2N).
The product of ratios is at most that bound to the power N. Add
the count term and an allowance for rounding. Both regularizers
omitted from this upper score are nonpositive.

Try less frequent rows first to obtain a useful score early. Before
a removal beats its parent, the best scored removal is a lower
bound on the runner-up should another one win. After a winning
removal, use the second-best removal seen. Skip an optimization
only if its ceiling is strictly below that floor and outside the tie
allowance. The full intact score can also rule out a row before
its damage diagnostics are needed. Removals that cannot enter
the retained set are counted together as before.

### Test relative phase

Two ends can each be well determined without identifying which ends go
together. The check acts on the named founders in every leading model,
including a leader discovered by refitting after a removal. For each pair
consider sites where the two sequences differ and their fitted patterns
agree within each label. Disputed bases cannot tie the two ends together.

For nomination, compute ordered constant-pair weights under the
fitted frequencies. The unassigned copy retains its estimated
mass and background allele probabilities. The carrier probability
of a named row is its expected copy count less the probability of
carrying two copies of it.

When comparing two labels i and j, start the other partners and
their forms at their fitted frequencies. Give i and j their mean
frequency, preserving their combined mass and the relative weights
of forms within each label. This keeps the screen from preferring
a phase just because i is more frequent than j. For a label whose
fitted mass f becomes g, add log(g/f) to each copy of that label in
the ordered pair table. Normalize the original and exchanged masses
under this same change of weights.

Test every physical cut. Also build groups of markers observed in
the same libraries, including groups interleaved in physical order.
In each library link consecutive informative differences, skipping
holes. The contrast d is the absolute difference between carrier
probabilities. At a marker take the largest absolute log likelihood
change for a single allele substitution, allowing either partner
allele. With u the smaller such value at the two ends, the link gains
d (1 − exp(−u)). Sum separately for libraries favouring each label.
For the two resulting supports a and b, rank the link by ab/(a+b).
This is half the harmonic mean and zero if only one side is represented.
Repeated copies from one side cannot dominate two sets with support
for both labels. For equal ranks prefer greater a+b, so measured
one-sided links come before gaps. Merge the strongest links first for a spanning tree,
completing disconnected parts with zero-weight links. Retain nested
partitions as well as individual pieces. Link weights only propose
groups. They contribute nothing to the likelihood.

For a proposed exchange between i and j, group the posterior mass
of ordered pairs as follows.

* Pairs containing neither disputed row or one of each keep their
  dosage. For each partner, keep the largest two label weights
  and sum the tail in log space. Remove any leading weights that
  are excluded before subtracting a smaller one. At least a third
  of the sum remains at the subtraction, even for extreme weights.
* For each other partner form, including the unassigned copy,
  combine the mass for i plus that partner with the mass for j plus
  the same partner. Include both copy orders.
* Combine the two-copy states i,i and j,j into one further group,
  summing over forms within each label.

Hold the partner fixed across the entire partition. Within a group,
sum the log likelihood change from i to j on each side using only
eligible differences. Call these sums x and y. In the two-copy group
both alleles change together. Giving both orientations the same prior,
the ratio of exchanged to original likelihood for this group is

    (exp(x) + exp(y)) / (1 + exp(x + y)).

For example, a completely unobserved side gives x = 0 and the ratio
is one. Several heterozygous markers share one possible partner.
They cannot each choose a new partner or each count the support
for identifying that partner again.

For each library add the unchanged mass and all the weighted ratios.
The same sum with every ratio set to one supplies the original
mass. Divide both by the same constant. This step exactly compares
the two constant-pair likelihoods on an undisputed panel at the
pooled frequencies. Where several forms represent one label, the
forms determine the group mass. Only differences agreed within
each label determine its orientation.

Several libraries could change partner together. Keeping the
starting frequencies fixed can make either arrangement appear to
win when supplied first. For each arrangement separately, accumulate
expected copies from its normalized pair weights. The two labels
start at equal frequencies, then each receives its own count. A
library can change its assignment between them even at K = 2. Count
a mixed pair once for each label and count a homozygote twice for
its label. Hold relative shares of forms within i or j fixed. Each
external form has its own frequency. Unassigned copies have fixed
mass. Include a half count per form in its frequency group.

Let c be these adjusted counts, C their sum and f the current
frequencies within the named population. The gain in the expected
complete-data objective at the update f′ = c/C is

    sum_r c_r log(f′_r / f_r).

This is a lower bound on the gain in the penalized constant-pair
fit from one expectation-maximization update. It comes from
maximizing the expected log prior on the copy draws with the same
frequency penalty as the full fit. Add the gain to each log
likelihood. Challenge the exchange if the difference in these
adjusted scores favours the original by less than log 9 within
rounding tolerance. This screening approximation does not certify
a bound on the difference after the full refit.

There is a cheap bound on a group's contribution. Let P and Q
be the sums of the positive log changes and the magnitudes of the
negative changes across the eligible markers. The numerator is at
most exp(P) + exp(−Q), achieved by separating the two signs. The
denominator is 1 + exp(P − Q). Their ratio is at most exp(min(P,Q)).
Skip a group only when its weighted bound is below its share of
machine precision relative to the unchanged mass.

Try exchanging ends across each weak physical or tree partition.
Among libraries observing a disputed site, sum d on libraries reaching
only one of the two sides. Assign the disputed site to the side with
more support. A tie leaves it out. These sites travel with an end but
cannot certify its connection. Complementary exchanges can coincide
or produce different hypotheses when observation patterns disagree.
Cross the distinct pieces of each label with those of the other,
retaining the alleles that were actually proposed. A combination that
would expand the number of observation patterns cannot be tested as a
rearrangement. Count it as untested and withhold the affected phase.

The screen decides which new alternatives to fit. A two-row exchange
that is already fitted must still compete, including when a challenger
becomes the leader. Cancel identical rows and check that the remaining
two words have the same sum at every site under both arrangements.
Use the same evidence for these rivals and for newly fitted exchanges.
Several observation models can reduce to one named panel. Resolve
them first. Only explanations tied with that panel's highest score
can contribute to either its phase comparisons or its release.
A worse explanation of the same panel gets no additional vote.

Every priced exchange competes in the complete ordered copying fit,
with the map, refitted frequencies and outside context. The empirical word penalty can
help choose a dictionary but cannot establish phase. Keep equally priced
phases for consensus. If a fitted comparison cannot distinguish the
two choices at odds of 9 to 1, withhold the less extensive side or both on
a length tie. A weak orientation already prevents release and retains
its measured evidence. Where a single-site comparison could otherwise
release an uncertain connection, separate a disputed pair from the
unaffected group. An exchange of two labels changes one shared sign.
The conditional genotype can remain a heterozygote even with equal
odds for its two orientations. Overlapping disputes with no unique
partner do not establish a shared sign. A shared
base remains callable when all the plausible phases agree on it.
Orientation can be unknown while a heterozygous dosage remains supported.

A library contributes at most L−1 links on L sites. There are
O(L min(N,L)) distinct edges. Sorting takes O(N L log L) work per
pair of named rows. Scoring all cuts for a fixed partner uses one
pass each over the physical order and the tree. Including unchanged
mass and all partners, time is O(N L K² (K + log L)) per leading
panel and peak storage is O(N K L + (N+L) K²).

For the whole search let W be the widest fitted panel before the
phase comparisons. Exchanges and removals cannot increase this
width. A leading panel spends one unit per observation mode from an
allowance of W (1 + floor(log₂ W))². Each unit can require work
across every pair of named rows. This keeps the total within
O(N L W³ log²(1+W) log(1+L)) even if new leaders keep appearing.
If a tied layer cannot be examined in full, report its size under
`unexamined phase leaders`, withhold calls and leave margins blank.
The screen uses constant pairs and one frequency update per arrangement.
A two-sided bridge can outrank one-sided groups even when those groups
contain many observations. With a single proposed phase this can leave
an alternative untested. The full search also grows competing panels.
The screen can miss an exchange when the map permits a change of partner,
a refit moves the weights, or a sparse group escapes the partitions.
The 9:1 criterion applies to actual comparisons. It does not certify
odds against untested arrangements.

Up to K new phase dictionaries can receive full fits. If an entire tied
layer exceeds the allowance, leave the affected margins blank. Intersect
the pieces on either side of every weak physical cut with the
interleaved groups. A piece containing a strict majority of
distinguishing sites keeps its assignment under every proposed
cut. An untested connection can withhold the other pieces, or all
of them if no such anchor exists. There is no special path for a depth, read
type or K. The same check applies to discovery, selection and feedback.

A poor ranking or a misleading constant-pair approximation can hide
a better solution.
The safeguarded updates can also reach different local maxima. Margins
compare these fitted candidates, either across all panels or across
counts. They give no probability that a panel is correct. Inspect
`omissions.tsv` for proposals that received only a ranking score and for
unvisited counts. Weak or private rows can be missed.

Each local marker block has two full-cohort results.

1. The **initial** fit estimates exposure. The strict training search
   passes alternatives within ten nats of its best fitted score and
   the leaders one row above or below that winner. The initial fit compares these panels and a
   single pooled sequence on all observed libraries. It fits new
   frequencies and recomputes support under the working observation
   law. If the depth profiles cannot supply an independent split,
   the full cohort must generate the proposals itself.
2. The **selected** fit can change any row and the count. It searches
   the full cohort under the chromosome's pooled unexplained-copy mass.
   It receives the same shortlist rule from the initial fit.
   All observed libraries participate in growth, including carriers of
   a sequence that never occurred in training.

A library with a single observed marker keeps the whole block and its map
distances. Each of the N libraries with observations contributes two exposed
copies. With no observations the library contributes no evidence and the
report records two unknown copies. The initial fit starts with one
unexplained copy out of 2N. For each exposed library, average the expected
number of unexplained copies over its observed sites. Pool across libraries
and initial blocks to get the chromosome's working mass
`(unexplained_copies + 0.5) / (exposed_copies + 1)`. Zero exposure gives
the prior mean of 0.5. Compare coverage alongside error rates.

### When missing sequence looks like another founder

Suppose one founder lacks a short stretch. Its carriers have different
partners. In that stretch, the reads can look homozygous for each
partner in turn. Treating these observations as intact sequences can
split the same founder into several rows.

For each finalist Haploom first fits the intact copying model. At
these frequencies the forward and backward messages give the log
likelihood ratio for changing one emission while retaining every other
observation. A lost founder allele affects every carrier of that row.
The surviving partner emits a homozygote. Two deleted copies cannot
emit an observed cell. Loss in a single library instead leaves one of
its two homologues, each with probability one half. A missing observation
changes neither likelihood. Both contrasts keep read order in the
intact evidence.

For two rows i and j let D be the sites at which they differ and S
the full interval between the first and last of those sites. A caller
can suppress one allele while preserving depth. Physical loss can reduce
the yield on D or on S. In particular, an observed heterozygote inside
the interval can contradict loss even where i and j have identical bases.

Let q be the expected number of affected copies at a site under the
intact fit. A non-carrier keeps full exposure. A carrier of one copy
keeps half. A carrier of two keeps none. The expected retained fraction
is 1 − q/2 both at positive depth and at measured zero. The implementation
sums the surviving masses directly. Conditioning q a second time on
having observed a surviving copy can make the depth comparison reward
an artefact of missing coverage. Missing AD supplies no measurement,
including when only one AD count is available.

A long molecule can supply many correlated observations. Within each
library use the same physical sharing curve as QC. Give each measured
site weight 1 divided by one plus the sum of its predicted overlaps
with all other measured sites in the block. Divide again by the larger
of one and that library's depth dispersion when available. A group of
m markers always sharing the same molecules contributes one unit before
dispersion. This adjusts the deletion comparison. The original counts
still generate the genotype likelihoods and enter the copying model.

Within each fold, fit the library and marker yields on available cells.
Apply the weights to counts and exposures together, normalizing each
library to its weighted total. For a proposed loss, multiply affected
exposures by the retained fractions and restore the library totals.
Normalize each table separately within a marker. The depth contrast
A(T) for footprint T sums weighted counts times the log ratio of the
two within-marker shares. With no depth information A is zero. A shared
change of site yield alone gives no preference for loss in a group.

For allele evidence, compute sharing on the informative footprint T.
Include other covered markers in T only. A distinguishing site retains
one effective observation if the same fragment also covers untested
markers. Two independent distinguishing sites retain two even when
each shares a read with many untested markers. Sum the weighted
conditional log likelihood ratios for suppressing row i to obtain G(T).
Depth dispersion belongs to the yield comparison A(T) alone. The
genotype likelihoods already account for uncertainty about alleles.

The implementation indexes occupied lag bins as ranges on the block.
Let w be a marker's full allele weight and d the sharing mass removed
with the other sites. Its weight on the retained footprint is
w/(1 − wd). The two directions of the comparison use the same ranges
and the same weights. With no overlap this reduces to the original sum.
For each excluded site, one vector counts observations that share
reads through that position in all libraries. Subtracting two vectors gives every library's
count inside a lag bin. Each comparison reuses the same packed weights
and needs one private table of counts with at most N × L entries. The
controller reserves this space for every concurrent comparison.

The mechanism has equal prior odds for depth-preserving and physical
loss. Split physical
mass equally between the two footprints. They coincide for contiguous
differences, so that the two half weights recombine. Directional odds are

    E(i,j) = exp(G(D))/2 + exp(G(D) + A(D))/4 + exp(G(S) + A(S))/4.

Before computing every profile, bound G at each site by allowing all
discounts for shared observations to be removed separately for either
sign. For the yield term first condition each marker on its total.
Restoring library totals multiplies the exposure of one library by
exp(s). By Jensen's inequality its gain is at most s times the
observed minus predicted library count before scaling. With lost
exposure z and initial total r, s = −log(1 − z/r) is convex. Bound
a positive initial residual using the chord from zero to total possible
loss. At affected sites add the positive decrease in expected count
times the maximum s. This is additive over any proposed footprint.
A zero surviving exposure gives no finite upper bound.

The technical component alone gives a lower bound on the largest pair
odds. Skip the two directions together only when both upper bounds are
below this lower bound and the threshold for withholding a call. Include
a rounding allowance in the direction of doing more exact work.

The pair's loss odds are the arithmetic mean of E(i,j) and
E(j,i). The smallest negative log of these pair odds is
`separation_nats`. A singleton has no rival. Suppression must beat
the intact interpretation after integrating direction to disqualify a
panel. A repair can remove a row only if the directional comparison
also favors suppressing it. The whole-span term contributes
exp(G(S) + A(S)) / (4(1 + E(i,j))) to the conditional probability of
loss between the differences. If this reaches the abstention threshold,
withhold the intervening bases too. A base shared by all the apparent
forms is not proof it survived a deletion. A tie within numerical tolerance can retain
the count with disputed bits unresolved. A pooled singleton competes in
every fit. See `omissions.tsv` for unvisited counts.

Suppose a common founder has a missing segment. When the other
parent supplies different sequences, the apparent words can differ
in that segment. A direct comparison of a smaller undamaged panel
with a larger fit that explains that damage can obscure a rare founder
elsewhere. Instead, draw an arrow from each disputed pattern to
every alternative that passes its directional loss test. Find the strongly connected components once and consider
those with no remaining outgoing arrows first. Within this set use
the least disputed pattern, preferring the better occupied one and
then the one explaining more neighbours. Canonical order resolves a
remaining tie. Remove only patterns pointing directly to a survivor.
Each row and column retires once, for O(K²) work. Each suppressed row
maps directly to a remaining witness supported by its directional
loss comparison.

Refit the narrower panel. Test whether it wins on its own evidence.
Higher prices precede lower ones and equal prices prefer wider parents
for the purposes of exploration. Charge each distinct reduction once,
allowing one first contraction per rejected profile, one full descent
of the widest panel and one additional contraction per new phase fit.
The number of new profiles is at most linear in the original number
of candidates and their maximum width. A narrower refit can score
higher than its parent. If an entire tied layer cannot be evaluated,
report the omission and leave both calls and margins unresolved.
Compose the reduction maps in order of increasing panel width. Select
the best explanation for each destination using the unrounded score,
then canonical sequence order. Combine the uncertainty masks of all
contributors tied with that same maximum.

The eligible price of a named panel is the best score of its own
observation patterns, including its own narrower fit. All patterns pay
their full sequence and count costs. Retain the ordinary copying states
of that winning explanation. Sum the fitted frequencies within each
named label and calculate each shared allele replacement and suppression
across its whole group. Compare setting every copy to ALT with
setting every copy to REF even when the original observed forms
disagree. Each pair of different patterns from the same
label carries two copies of that label. A disagreement that admits
mutual loss stays disputed. A single arbitrary partner cannot replace
the evidence of the others. Carry both the winning sequence set and the
supporting observation patterns to the next fit as nominations only.

The candidate table reports the number of fitted patterns as
`observation_modes` and the gain over the narrower panel's own fit
as `profile_gain_nats`. For each eligible panel the narrower model's
score components are retained, while its reported frequencies sum
the contributing observation states. The stored `mode_source` is the
index of that observation model or −1 for a direct fit. Its mapping
to the reported labels is stored in the eligible candidate's `labels`.
A genuine founder can remain unresolved when
only a few sites or copies distinguish it.

At release the directional odds concern the allele on a particular row.
For localization, each founder has an intact state and all contiguous
damage intervals, with endpoints uniform over valid pairs. Each of the
K founders and N informative libraries has prior odds 1/(K+N) of a
damage event. Different sources can be affected simultaneously. Their
normalizers cancel when assessing one row. A severe problem elsewhere
therefore cannot by itself turn a disputed allele into a release. The
raw per-library contrasts remain available as diagnostics.

A forward and backward log sum measures risk at each site across
all intervals. The conditional calculation holds depth fixed. The
joint calculation averages technical and physical loss with equal
weights for the entire event. To localize it in linear time, hold
the fitted library yields fixed and condition each marker on its
observed total. The marker-wide physical contrast adds the observed
counts times the log retained fraction and subtracts the total times
the log mean retained fraction weighted by baseline exposure.

Sharing depends on the interval being tested. A short deletion can
be hidden by the many other markers on a long read if a whole-block
weight is used everywhere. For each site, group intervals by the
distance to their farther endpoint. A singleton contributes the
undiluted allele contrast. A farther endpoint at least r and less
than 2r markers away covers at least r sites on one side, and at
most 4r−1 sites altogether. Use powers of two for r and sum library
bounds before taking the extreme across possible distances.

When this bound cannot certify a decision, partition the possible
start and end pairs by symmetric halving. Apart from singleton choices,
the variable range of either endpoint is at most half the common
core. Each included marker shares at least with the sites between
it and that core and at most with those on the longest possible
interval. A forward and backward sum gives upper mass covering
the marker and lower mass elsewhere. Divide the former by the sum
of both for an upper risk. There are linearly many groups of total
span O(W log W) for width W. This conservative bound can withhold
a call which a direct sum would permit. It never discards a possible
loss based on whole-block dilution.

A call must remain supportable under both readings of coverage. Use
the larger of the two normalized risks for withholding a responsive
allele. This conservative decision protects calls where the fitted
depth law is uncertain. Neither risk contributes another term to the
founder count score.

This is a **composite comparison**. Adjacent conditional contrasts use
overlapping evidence. The read covariance is estimated from aggregated
depths. A single interval within one row can obscure additional damage
elsewhere on that same row. The comparisons do not estimate a population
rate of structural deletion.

### Allele calls and confidence

The [release calculation](../haploom/local_release.py) compares each
allele with its reversal in every carrier of that row, holding the other
bits and fitted frequencies fixed. It also tests joint reversals of
nested groups of rows whose allele changes affect the same samples.
A well resolved unrelated row cannot establish the orientation of this
group. Suppose a diploid has one REF and one ALT copy.
Swapping them together preserves the dosage. Reversing either one in
isolation would turn the genotype into a homozygote. Both one-bit
comparisons can therefore favour the printed sequence while the joint
orientation remains unknown.

To nominate groups, give each library a response of 1 − exp(−|d|)
for a change in log likelihood d from reversing one bit. The shared
response is the smaller of two responses. Sum it with each row's
direction, take the smaller absolute sum and divide by the geometric
mean of their total responses. This distinguishes two rows that
depend entirely on one another from two that share only one weak
link. The calculation ranks groups for joint testing. It contributes
no further likelihood.

The ordered read evidence informs the panel and the individual allele
contrast. For joint reversals Haploom tests the dosage anchor after
averaging over read order. A marker on the same molecule cannot
independently name the two rows on another molecule. This conservative
check can leave phase unresolved even within a strongly linked run.
The empirical sequence code alone cannot turn a weak read contrast
into a confident allele. Only a separately learned outside prediction
can contribute extra support.

For each row, Haploom keeps the weakest support for its printed
direction among the joint reversals it tested. A tie or a better
reversal leaves that direction unresolved. Rows governed by the same
challenge share an orientation. When a smaller group has a stronger
challenge, the remaining rows still inherit the wider comparison.
Their weight then describes the wider reversal. This is a bounded
search and can miss other joint alternatives.

For one cell, `conditional_alt` is the ALT probability in the printed
orientation. With orientation weight m and conditional probability p,
`marginal_alt` is `m p + (1−m)(1−p)`. When combining two named copies,
use a shared reversal within an `orientation_group` and independent
reversals across groups. Read `orientation_probability` in `alleles.tsv`
for each row. The column summaries show the lowest group weight.
A simulation of both homologues from separate marginal probabilities
can erase evidence for heterozygosity. The pilot and calibration first
predict dosage within each tied panel and then average predictions.

The names on local rows are arbitrary. To align a proposed row across
tied dictionaries, consider its nearest word in each. Count the sites
where these words disagree. On the remaining sites, every competing
word must differ more often than that count. This proves the match
is unique from any of the tied dictionaries. An example is 000000
and 111111 tied with 000011 and 111100. The first four bases agree
under a unique alignment. The last two have no resolved connection
to the first four. Both arrangements remain available to assembly.
Rows without a proved correspondence share an exchangeable class.
A missing class in one dictionary cannot support a consensus call.

A local call needs agreement across tied explanations and at least 0.9
support for the allele after accounting for orientation. Withholding
costs one tenth as much as a wrong local allele. The direct evidence
must also include two favourable carriers by count or expected mass.
One sample gets at most one vote per cell. Its probability of carrying
the row must exceed one half for that vote. A plausible alternative
involving allele loss can leave the cell unresolved.

Haploom estimates confidence from the held-out libraries using the same
training fit that proposed sequences. Training never uses the pooled
unexplained mass, the fitted outlier rate or an assembly context. The
comparison on held-out reads uses the working genotype outlier rate in
both hypotheses. This allows an isolated outlier to have an explanation
other than an allele error shared by all carriers. This estimate is
conditional on the upstream read law, filtering, working map and shared
outlier estimate. The validation contrast never counts as another read.

At each marker Haploom compares the training prediction with a model in
which one unknown founder row draws a fresh allele with equal probability
of REF or ALT. All carriers of that row share the draw. For each possible
row it sums over the allele and the shared reversal of its group after
combining the held observations. It averages these likelihoods across
rows and tied panels. Other rows contribute through their marginal
probabilities, an approximation when many carriers share several rows.

The fitted rate is pooled across the chromosome. As for the marker
mixture in QC, a Beta(1,2) prior contributes one clean observation.
With few validation sites this prevents a slight preference for redraw
from setting its probability to one everywhere. It can pull a high true
rate down. A block without an independent split supplies no calibration
evidence. Its sites retain
the chromosome rate, just like a site with equal likelihoods under
both explanations. With no information anywhere on the chromosome
the adjustment is zero. The per-marker
`selected_failure_probability` is the estimated probability of a single
redraw. If this probability is f and a full-data panel has K rows, each
row has probability f/K of a redraw. The `calibrated_` columns move
toward one half by that fraction. A repeated row draws only once, and
two different rows cannot both redraw at the same marker. The original
local calls stay fixed.

The full-data calls also depend on the pooled unexplained mass.
AD counts alone cannot identify the molecules
that carried the reads. If depth is constant throughout a library,
physical overlap may be unresolved. A working overlap of zero then
leaves the observations independent conditional on the inherited
copies. Even with well estimated overlap, a single representative
cannot describe several molecules that each span many markers.
Confidence is conditional on the leading panel. Only panels within
the numerical tie band participate in the consensus. The report gives
this band in `objective_tie_band_nats` and the gap to the next eligible
panel in `margin_nats`. A close second can explain the same reads with
a different founder sequence. Relatedness and shared reads can also
make support look stronger than it is. A whole row with few transmitted
copies can be wrong even when its reported allele probabilities are
close to zero or one. The calibrated probabilities address the fitted
allele redraw risk. They give no empirical error guarantee for founder
identification or for a particular class of reads.

## Resume and copy local panels

The standalone `discovery` command accepts an initialized run directory
and returns just the per-chromosome discovery entries. It gathers missing
prerequisites and reuses a compatible family checkpoint. After
[scattering the raw observations](haploom-execution.md#independent-jobs-and-copies),
you can request one chromosome at a time with `--contigs`. Separate
invocations need separate resource grants. The pilot selection and
family fit stay shared. See [which chromosomes are included](haploom-execution.md#choose-chromosomes).

The automatic pilot commits each chosen block to a shared file. It
stores the scores and, for a fitted split, the proposed sequences and
conditional predictions needed by discovery. The next fit can reuse
these only with the same fitter, public input, sample order, projected
markers and distances. Changing a fallback rate reruns training wherever
the projection changes. Even explicit reuse of an older relatedness
result keeps its outlier estimate without adopting old training fits.
The `relatedness.pilot` status entry lists the total and completed blocks.
A copy through relatedness or discovery preserves the committed blocks
and all their inputs. Resuming uses those scores, including completed
blocks without an informative fit. Reports from different family fits require
separate output directories even when their public observations coincide.

Try copying just the saved panel for chr1, inspecting its tables and
continuing the copy on one CPU. Use fresh names for both destinations.

```sh
bin/haploom copy local-study --through discovery --contigs chr1 --output local-copy --cores 1 --memory-limit 2GiB
bin/haploom report local-copy --stage discovery --contigs chr1 --output local-tables --cores 1 --memory-limit 2GiB
bin/haploom discovery local-copy --cores 1 --memory-limit 2GiB
bin/haploom status local-copy --json
```

The copy keeps the entire input and the family fit with its observation
and quality dependencies on both chromosomes. The final discovery step
reuses chr1 and computes chr2. Inspect `reused`, `initial_reused` and
`selected_reused` for each chromosome. Repeating the report command
repairs missing or changed derived files from a complete checkpoint.
Use `local-tables/output_selection.json` to find the current subdirectory
under `local-tables/discovery`. Repeat discovery to restore the run's
own reports. A separate report destination has its own selection.

In JSON status, `stage` is the furthest stage with saved work. The
top-level `state` summarizes its required records and reports an error
if any checked product is stale or unreadable. Inspect `contigs` for
raw observations and `discovery` for local fits. A chromosome can be `missing`, `partial`,
`complete` or in `error`. Each partial checkpoint reports the planned
`blocks` and committed `initial` and `selected` counts. The chromosome
has a single checkpoint and one writer. It groups completed replies
already available at each write, keeping the planned ordinal of every
block. A data sync precedes the group's commit flag. An interruption
before publication leaves the earlier committed groups available and
the incomplete group eligible for recomputation. The counts alone do not
identify which blocks finished. Calibration must also commit before a
chromosome is complete. Restart from the run directory to fit the missing
blocks, even after copying a partial chromosome. For completed panels `tables_current`
refers to the run's own tables. Status checks metadata. Reading the
panels verifies the stored data.

Use [resource limits](haploom-execution.md#resource-and-failure-behaviour)
on every invocation. `--lanes 1` limits concurrent chromosome writers.
Independent blocks within a chromosome can still share the CPU grant.
The pilot, discovery and assembly feedback plan the block and sample work
together. When many blocks are ready, a worker can fit a wide block in a
separate interpreter. The parent reads the counts and sends only the
calibration entries needed by the block. The worker computes its likelihoods
and fits its rows. During the fit, the controller can lend idle cores to that
worker for independent sample batches and founder pairs. It reserves the additional
scratch space as a group. When another caller needs the capacity, the
worker returns the loan after the current batch finishes. Any remaining
loan ends with the worker's reply. Positions within a
sample stay in order. Small blocks can start while a larger one waits for RAM. If a panel needs
more space, the writer saves the completed work before the controller
replans. Reductions, published rows and table entries follow genomic
order regardless of completion order. A warm worker pool can format
several blocks at once for the chromosome writer.

Allow RAM for family evidence, the active blocks, their candidate panels,
worker processes and the final chromosome result. If the grant cannot
hold one required task, increase the memory allowance within the available
resources and resume. The first call can also need compilation.

## Evaluate a simulated discovery run

Score both complete local fits against the hidden founder sequences with
the same markers and samples that entered the public analysis. The
default evaluates the latest complete result on each included chromosome.
This can combine assembly on one chromosome with selection on another.
Use `--stages initial` for discovery or `--stages selected` for a uniform
selection comparison. Choose `--stages all` to include every available
stage, including assembly. Use `--contigs` for an included subset.

```sh
bin/haploom evaluate simulated-panels --stages all --output local-scores --cores 2 --memory-limit 2GiB
```

Use the simulated run from the example above and a fresh destination for each evaluation. A native run always uses its own simulation truth.
A fit from a public BCF needs
`--truth PATH` pointing to the corresponding complete simulation package,
even after relocating it. This checks compatibility. If two simulations
produced identical public observations, only the person pairing files
can identify which one generated that BCF. The scorer checks the package, BCF content,
chromosomes, samples, stored evidence and fitted positions. The inference
commands never need this extra truth argument. Automatic selection
(`available` or `all`) records unfinished chromosomes under `skipped`.
An explicit stage requires all requested dictionaries.

### Count distinct recovered sequences

Start with the sequence counts in `founder_components.csv`. A target is
a founder transmitted somewhere in that interval, according to the
homologue counts used for evaluation. Count identical sequences once on
the evaluated markers. The same sequence in different blocks counts once
in each block. A projected block with zero inferred rows contributes
every distinct transmitted sequence to the missing count. Its markers
remain uncovered. A block without projected markers has no local sequence
target. The chromosome summary adds those local counts. It does
not estimate the number of chromosome-length founders.

| Measure | Meaning |
|---|---|
| `distinct_transmitted_sequences` | Number of distinct targets in the unit |
| `recovered_sequences`, `missed_sequences` | True sequences with and without a unique closest assignment from at least one nonempty predicted row |
| `repeated_sequence_rows` | Further unambiguous rows pointing to an already credited sequence |
| `empty_sequence_rows`, `tied_sequence_rows` | Predictions with no calls, or with calls at equal minimum distance to multiple distinct targets |
| `rows_without_transmitted_target` | Nonempty predictions in units with no eligible truth |
| `unassigned_sequence_rows` | Total of the preceding four categories |
| `strong_sequence_matches` | Distinct targets with a unique nearest assignment covering at least 90% of the unit and disagreeing at no more than 1% of called alleles |
| `sequences_without_strong_match`, `rows_without_strong_match` | Distinct targets and predictions left over after crediting at most one strong match per target |
| `row_count_deficit`, `excess_row_count` | Positive shortfalls and surpluses in row number relative to distinct targets, counted separately in each interval |

Distance counts disagreements on called sites. A weak match can contain
substantial errors or little sequence. Repeated assignments may include
different fragments of a founder. Distinct identity recovery and both
strong-match shortfalls therefore accompany the row-count differences.
These are evaluation rules only. The original all-founder assignment and
allele error totals below remain separate.

### Read the files

* `summary.json` lists every configured chromosome under `configured`,
  those kept for reconstruction under `included` and the scored set
  under `contigs`. A configured chromosome outside `included` was
  excluded. Check `skipped` for missing results in the requested set.
  The summary also records the requested stages, package identities,
  seed, replicate and aggregate rates. A rate without a denominator is null.
* `founders.csv` and `founder_components.csv` give the counts per
  chromosome and per block. Every original simulated marker contributes to
  the truth denominator. A removed site or unmatched truth allele counts
  as missing. Copy counts distinguish absent, single and multiple observed
  homologues after excluding founder deletions. A represented allele can
  still be unidentifiable.
* `founder_matches.csv` includes unassigned rows on both sides and
  zero-based alternative labels. The [objective](../haploom/local_score.py)
  minimizes one-to-one mistakes plus withheld cells. The best independent
  match for each row can hide duplicated or omitted sequences. At equal
  cost the reported assignment prefers more calls and then a conservative
  allocation of mistakes to represented and single-copy cells. The
  alternatives preserve ties in the primary objective.
* Segment labels can switch within a block at a cost of 20 mistakes.
  The split-adjusted score also charges 20 per row at each subsequent
  component. These labels measure local sequence agreement. They do not
  establish a crossover, a biological founder count or an identity shared
  between components.

## Limits of local evidence

The supported recovery target is up to 20 founder haplotypes.
The search can visit larger counts. Results above 20 are exploratory.
The discovery stage stops with independent local panels. Rows can
differ only at alleles that the release withholds. Count these rows when
checking for overestimation. Treat a distinction confined to unresolved
sites as uncertain. A deleted homologue or allele-dependent mapping
failure can mimic a new local sequence. Depth alone cannot distinguish
that effect from a drop in the coverage of both copies.

A library can have no reads anywhere inside a block even when other
libraries establish its founder sequences. A local prediction for that
library can use frequencies but cannot follow the inherited label from
another block. Shorter blocks make this more likely inside a long gap.
Keep recovery of founder alleles separate from reconstruction of
individual offspring across such gaps.

An experimental
[numerical interface](../haploom/local.py) accepts supplied
[`LocalContext`](../haploom/local_release.py) predictions keyed by block.
Their producer must exclude the whole target block's observations.
Only independently released outside support can substitute for the
direct carrier requirement. A completion cannot witness itself. Repeated
templates share their probability mass. Continue to
[chromosome assembly](haploom-assembly.md) (`--stop-after assembly`) for
whole-chromosome linking, leave-block-out fixed-slot cavity feedback, founder
count refinement and conservative release. Downstream painting, final
pedigree inference and exports remain open.
