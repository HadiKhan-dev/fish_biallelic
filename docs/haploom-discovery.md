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
`target_cm` and `blocks` in each chromosome's discovery receipt. Resume
keeps this choice. To change it, use a new run directory. The direct
Python functions `haploom.local.pilot` and `haploom.local.discover`
accept the same `target_cm` keyword.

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
   active samples.
   Identical or reversed depth profiles stay together. With just one
   profile there is no independent split.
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
| `blocks.tsv` | One row per block and stage, `initial` or `selected`. The retained interval includes `start` and excludes `stop`. Check `projected`, `status`, active samples, row count, calls, withheld cells, ties and margins. |
| `sites.tsv` | Join `block` and `column` to the retained index. Inspect the two orientation probabilities and the selected site failure weight. |
| `candidates.tsv` | Candidate zero represents a fitted block at this stage. Inspect its components in natural log units, origin, convergence, ties, and `distinguishable`. A rejected candidate retains its fit and separation margin with a blank objective. |
| `rows.tsv` | Each candidate's local row index, frequency conditional on a named copy, proposed binary sequence and allele-loss ambiguity mask. A blank mask means unevaluated. |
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
`rejected_leaders` counts blocks where such a profile had an intact score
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
favor a longer interval. In target units, a gap of length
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
Growth can look past one disappointing row count. Once two
successive counts both score below the best smaller count it stops
expanding. It can also run out of distinct sequences or reach the
number of sampled copies or possible distinct words. A stop concerns
the proposals explored, without ruling out a better larger dictionary.

If every map interval in a block is zero, a change in row frequencies
cannot change the conditional likelihood of its earlier reads for a
given pair of founder labels. During frequency fitting the worker can
reuse that product up to the last marker, including changes of read
order. It computes the final sum anew at each frequency. It discards
the product before testing another panel. A nonzero transition anywhere
requires the full calculation.

The panel score includes the forward log likelihood, the sequence
probabilities, a prior on the row count, a frequency regularizer and
a conditional check for loss of a copy. If there are K distinct rows,
the count prior is
1 / (K (K + 1)). Going from nine to ten costs about 0.201 nats for
the count itself. Specifying the added row usually costs much more.

At each marker take the mean ALT frequency in the background laws of
libraries with observations on the block. For a row of L alleles let C
be the product of their frequencies. With unequal founder transmission,
this estimate can give a genuine rare sequence very little probability.
Assign the entire row probability (C + 2⁻ᴸ) / 2. This adds at most log(2)
nats to the cheaper of the two codes. Equal weights give the smallest
worst-case bound. The choice applies to the complete sequence, with no
comparison to another candidate row. Subtract log(K!) from the panel
cost because row order carries no information.
For example, with equal allele frequencies at all 627 markers,
a tenth row costs 627 log(2) − log(10), about 432.30 nats.
A one-marker variant pays the same price as any other row under
those equal frequencies. This limits the incentive to split a founder
to explain shared read errors. Two genuinely different founders with
only one distinguishing site can also be indistinguishable in a local
fit, especially when few copies carry the distinguishing allele.

Every proposed row pays for the full word, including alleles without
an observed carrier. Increasing the number of concordant sites can
therefore hide a real founder with few distinguishing sites. A single
site provides limited evidence even at high depth because the model
allows genotype errors. Extra copies and independent differences help.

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

Each full fit must pass the same separation test to lead the search
or appear as a possible winner. At nomination, after competing rows
and after joint edits, a rejected panel whose intact score is
competitive can suggest deleting an unsupported row. Try both that
removal and an ordinary refinement of the surviving panel. Each of
those repair steps has a linear budget in the largest fitted row count.

At each descent step, take the tied eligible leaders with at least
two rows together. Fit every single-row removal from the group if the
total rows in the group fit the initial leader's row count K and
some refinement budget remains. Otherwise record the omission. For
example, two tied eight-row panels need sixteen trials in a round
with eight slots. The search records the omission for the whole group. The top eligible removals can receive further refinement
even if they lose to their parents. Repeat only on improvement.
If every removal fails separation, record this and end the descent.
When a removal beats its parent the search retains the two best
eligible removals if available. This preserves the second score for
`margin_nats` even if both panels beat the parent. Only the leading
removals receive refinement. Other trials contribute to the omission
counts. Discovery, selection and feedback use the same challenge.
The bit length of the initial K limits the number of rounds. Up to K removals in total can
receive full repairs. A tied group that would exceed the remaining
budget stops the descent with an explicit omission. These bounds keep
the search within O(K³ log K) work at fixed block length, sample size
and iteration limits.

A poor ranking or a misleading constant-pair approximation can hide
a better solution.
The safeguarded updates can also reach different local maxima. Margins
compare these fitted candidates, either across all panels or across
counts. They give no probability that a panel is correct. Inspect
`omissions.tsv` for proposals that received only a ranking score and for
unvisited counts. Weak or private rows can be missed.

Each local marker block has two full-cohort results.

1. The **initial** fit estimates exposure. The strict training search
   proposes the leaders at each count and alternatives within ten nats
   of the best score. The initial fit compares these panels and a
   single pooled sequence on all observed libraries. It fits new
   frequencies and recomputes support under the working observation
   law. If the depth profiles cannot supply an independent split,
   the full cohort must generate the proposals itself.
2. The **selected** fit can change any row and the count. It searches
   the full cohort under the chromosome's pooled unexplained-copy mass.
   The initial leaders and close alternatives supply starting sequences.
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

Compare each row against every other row where they differ. Sum
the conditional log evidence for keeping that row across those sites.
The weakest such margin is `separation_nats`. A singleton has no rival.
A margin below zero beyond numerical tolerance means that suppressing
those distinguishing alleles fits the observations better in this
comparison. Such panels can still suggest a repair. A tie can retain
the count with the disputed bits unresolved. A pooled singleton is a
candidate in every fit. Check `omissions.tsv` for unvisited counts.

At release Haploom also asks where a loss could lie. It averages
over affected founders or libraries and nonempty contiguous intervals.
Each interval receives the sum of the conditional log ratios within it.
A running log sum weights the intervals by their likelihood ratios.
Intact and affected explanations have equal starting weight. A responsive
bit is withheld if its loss probability meets the abstention cost.
This location check adds no second term to the founder count score.

This is a **composite comparison**. Neighboring contrasts condition on
overlapping evidence. The library contrast averages over the surviving
homologue separately at each site. A single event may dominate others,
and a long partial loss can obscure support elsewhere in the block.
These diagnostics cannot estimate a physical rate of deletion.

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

The fitted rate is pooled across the chromosome. A block without an
independent split supplies no calibration evidence. Its sites retain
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
has a single checkpoint and one writer. It records each result with its
planned block number as soon as it finishes. The counts alone do not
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
worker for independent batches of samples. It reserves scratch space for
each loan and releases it when the worker returns. Positions within a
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
default evaluates the selected panels. Supply `--stages initial` to
inspect just discovery, `--stages selected` to require selection, or
`--stages all` for both. Use `--contigs` for an included subset.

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
